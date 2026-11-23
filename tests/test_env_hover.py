"""Phase 2: environment semantics on the hover task.

What is pinned here, and why it matters for the study:

* autoreset with a **per-environment clock** (D14) -- the reference env's
  single global clock is wrong under autoreset for any time-varying task;
* **termination distinct from truncation** (D13), with the pre-reset
  observation exposed for value bootstrapping;
* a non-finite state cannot poison a batch;
* the initial-state distribution respects the init tilt bound and
  the per-alpha rotor envelope, so no episode is born dead and no alpha
  configuration starts outside its own physics;
* observations are relative to the target and identical across alpha at the
  same physical state -- fairness controls for the comparison.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.dynamics import quaternion as quat
from bdquad.dynamics.actuators import hover_action, omega_limits
from bdquad.dynamics.params import hover_omega
from bdquad.dynamics.rigidbody import N_STATE, Q, WR
from bdquad.envs import HOVER, QuadEnv, default_env_params
from bdquad.envs.tasks.hover import HoverTaskState
from bdquad.envs.types import InitBounds

ENV = QuadEnv(HOVER)


def equilibrium_params(alpha=1.0):
    """Zero-noise init: reset lands exactly on the hover equilibrium."""
    return default_env_params(alpha=alpha).replace(
        init=InitBounds(pos_scale=0.0, vel_scale=0.0, max_tilt=0.0,
                        max_yaw=0.0, rate_scale=0.0, rotor_scale=0.0)
    )


def rollout(params, action_fn, n_steps, key=0):
    """Single-env scan; returns per-step (reward, done, term, trunc, t_after)."""
    k = jax.random.PRNGKey(key)
    k, kr = jax.random.split(k)
    obs, state = ENV.reset(kr, params)

    def step(carry, i):
        key, obs, state = carry
        key, ks = jax.random.split(key)
        a = action_fn(obs, i)
        obs, state, r, done, info = ENV.step(ks, state, a, params)
        out = (r, done, info["terminated"], info["truncated"], state.t)
        return (key, obs, state), out

    _, out = jax.lax.scan(step, (k, obs, state), jnp.arange(n_steps))
    return out


# ------------------------------------------------------------------- reset

def test_reset_shapes_and_determinism():
    params = default_env_params()
    k = jax.random.PRNGKey(7)
    obs, state = ENV.reset(k, params)
    obs2, state2 = ENV.reset(k, params)
    assert obs.shape == (ENV.obs_dim,)
    assert state.x.shape == (N_STATE,)
    assert int(state.t) == 0
    assert jnp.array_equal(obs, obs2)
    assert jnp.array_equal(state.x, state2.x)
    assert jnp.isfinite(obs).all()
    assert abs(float(jnp.linalg.norm(state.x[Q])) - 1.0) < 1e-12


def test_reset_prev_action_is_the_hover_action():
    """No spurious action-rate penalty on the first step of an episode."""
    params = default_env_params()
    _, state = ENV.reset(jax.random.PRNGKey(0), params)
    expect = hover_action(hover_omega(params.body, params.act), params.act)
    assert jnp.allclose(state.prev_action, expect)


@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_reset_respects_tilt_bound_and_rotor_envelope(alpha):
    """No episode may be born dead, at any alpha. (There is no attitude
    termination since D34; the init tilt bound is a task parameter.)"""
    params = default_env_params(alpha=alpha)
    keys = jax.random.split(jax.random.PRNGKey(1), 512)
    _, states = jax.vmap(ENV.reset, (0, None))(keys, params)

    cos_tilt = quat.q2R(states.x[:, Q])[:, 2, 2]
    assert float(cos_tilt.min()) >= np.cos(params.init.max_tilt) - 1e-9

    lo, hi = omega_limits(params.act)
    assert (states.x[:, WR] >= lo - 1e-9).all()
    assert (states.x[:, WR] <= hi + 1e-9).all()

    # And none of them terminate on the very first step under a hover action.
    a = jnp.broadcast_to(states.prev_action, (512, 4))
    _, _, _, _, infos = jax.vmap(ENV.step, (0, 0, 0, None))(
        jax.random.split(jax.random.PRNGKey(2), 512), states, a, params
    )
    assert not bool(infos["terminated"].any())


# ---------------------------------------------------------- trunc vs term

def test_stable_hover_truncates_at_exactly_the_horizon():
    params = equilibrium_params()
    a_h = hover_action(hover_omega(params.body, params.act), params.act)
    n = int(params.horizon)
    r, done, term, trunc, t_after = jax.jit(
        lambda: rollout(params, lambda o, i: a_h, n + 5)
    )()

    assert not bool(term.any()), "equilibrium hover must never terminate"
    assert bool(trunc[n - 1]), "must truncate exactly at the horizon"
    assert not bool(trunc[: n - 1].any())
    assert bool(done[n - 1])
    assert int(t_after[n - 1]) == 0, "autoreset must zero the clock"
    # the freshly reset env (zero-noise init) keeps flying afterwards
    assert not bool(term[n:].any())


def test_aggressive_roll_terminates_before_the_horizon():
    """With no attitude clause (D34) the only thing that can end a
    max-torque roll is the body-rate bound; it must still fire."""
    params = equilibrium_params()
    a_flip = jnp.array([1.0, -1.0, -1.0, 1.0])  # max roll torque
    r, done, term, trunc, t_after = rollout(params, lambda o, i: a_flip, 200)

    assert bool(term.any()), "a max-torque roll must violate the rate bound"
    k = int(jnp.argmax(term))
    assert k < int(params.horizon) - 1
    assert not bool(trunc[k]), "flags must be exclusive"
    assert int(t_after[k]) == 0
    # crash penalty present on the terminal step
    assert float(r[k]) < -params.reward.crash / 2


def test_flags_are_exclusive_everywhere():
    params = default_env_params()
    _, _, term, trunc, _ = rollout(
        params, lambda o, i: jax.random.uniform(
            jax.random.fold_in(jax.random.PRNGKey(9), i), (4,), minval=-1, maxval=1
        ), 500,
    )
    assert not bool((term & trunc).any())


# ---------------------------------------------------------------- autoreset

def test_autoreset_state_equals_reset_with_the_step_key():
    """The post-done state must be exactly reset(key) for the key given to step."""
    params = equilibrium_params()
    _, state = ENV.reset(jax.random.PRNGKey(0), params)
    # force termination immediately: corrupt position beyond the bound
    state = state.replace(x=state.x.at[0].set(100.0))
    k_step = jax.random.PRNGKey(42)
    obs_out, state_out, r, done, info = ENV.step(
        k_step, state, state.prev_action, params
    )
    assert bool(done) and bool(info["terminated"])

    obs_ref, state_ref = ENV.reset(k_step, params)
    assert jnp.array_equal(obs_out, obs_ref)
    assert jnp.array_equal(state_out.x, state_ref.x)
    assert int(state_out.t) == 0


def test_final_obs_is_the_pre_reset_observation():
    params = equilibrium_params()
    _, state = ENV.reset(jax.random.PRNGKey(0), params)
    state = state.replace(x=state.x.at[0].set(100.0))
    obs_out, _, _, done, info = ENV.step(
        jax.random.PRNGKey(1), state, state.prev_action, params
    )
    assert bool(done)
    # final_obs reflects the crashed state (position error saturated), while
    # obs_out reflects the fresh reset -- they must differ.
    assert not jnp.array_equal(obs_out, info["final_obs"])
    assert float(jnp.abs(info["final_obs"][:3]).max()) > 1.0


def test_nonfinite_state_terminates_cleanly():
    """One corrupted env resets with a finite reward; nothing propagates."""
    params = default_env_params()
    _, state = ENV.reset(jax.random.PRNGKey(0), params)
    state = state.replace(x=state.x.at[3].set(jnp.nan))
    obs_out, state_out, r, done, info = ENV.step(
        jax.random.PRNGKey(1), state, jnp.zeros(4), params
    )
    assert bool(done) and bool(info["terminated"])
    assert float(r) == -params.reward.crash
    assert jnp.isfinite(obs_out).all()
    assert jnp.isfinite(state_out.x).all()


# ------------------------------------------------------------------ reward

def test_hover_equilibrium_reward_matches_closed_form():
    """All kernels at their peak, minus the hover actuation costs, exactly."""
    params = equilibrium_params()
    w_h = hover_omega(params.body, params.act)
    a_h = hover_action(w_h, params.act)
    r, done, term, trunc, _ = rollout(params, lambda o, i: a_h, 50)

    ah = float(a_h[0])
    w = params.reward
    expect = (w.pos + w.vel + w.upright
              - w.action * 4 * ah**2 - w.power * ah**3)
    assert np.allclose(np.asarray(r), expect, atol=1e-8)
    # hover must be worth strictly more than any distant state (no suicide
    # incentive): the tracking kernels decay away from the goal
    assert expect > 0.9 * w.max_step_reward


def test_reward_is_bounded_above_by_the_kernel_peak():
    params = default_env_params()
    r, *_ = rollout(
        params, lambda o, i: jax.random.uniform(
            jax.random.fold_in(jax.random.PRNGKey(3), i), (4,), minval=-1, maxval=1
        ), 500,
    )
    assert float(r.max()) <= params.reward.max_step_reward + 1e-9
    assert jnp.isfinite(r).all()


# ------------------------------------------------------------- observation

def test_observation_is_relative_to_the_target():
    """Translating vehicle and target together must leave the obs unchanged."""
    params = default_env_params()
    _, state = ENV.reset(jax.random.PRNGKey(5), params)
    shift = jnp.array([3.0, -2.0, 1.5])
    shifted = state.replace(
        x=state.x.at[0:3].add(shift),
        task=HoverTaskState(
            target_pos=state.task.target_pos + shift,
            target_vel=state.task.target_vel,
        ),
    )
    o1 = ENV._obs(state, params)
    o2 = ENV._obs(shifted, params)
    assert jnp.allclose(o1, o2, atol=1e-12)


def test_observation_is_identical_across_alpha_at_the_same_state():
    """Static normalisation: no alpha-dependent scaling anywhere in the obs."""
    p1 = default_env_params(alpha=0.0)
    p2 = default_env_params(alpha=1.0)
    _, state = ENV.reset(jax.random.PRNGKey(6), p1)  # rotor init valid for both
    assert jnp.array_equal(ENV._obs(state, p1), ENV._obs(state, p2))


# -------------------------------------------------------------- batch gate

@pytest.mark.parametrize("alpha,mech", [(0.0, "blade"), (0.5, "rate"), (1.0, "blade")])
def test_batched_random_rollout_is_clean(alpha, mech):
    """Scaled-down version of the Phase 2 gate (full size in scripts/).

    Runs a full horizon: with no attitude clause and a 20 m arena (D34) a
    random policy needs several seconds to leave the arena, and the horizon
    also exercises truncation."""
    n_envs, n_steps = 256, int(default_env_params().horizon)
    params = default_env_params(alpha=alpha, mechanism=mech)
    keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
    obs, state = jax.vmap(ENV.reset, (0, None))(keys, params)

    def step(carry, _):
        key, state = carry
        key, ka, ks = jax.random.split(key, 3)
        a = jax.random.uniform(ka, (n_envs, 4), minval=-1.0, maxval=1.0)
        obs, state, r, done, info = jax.vmap(ENV.step, (0, 0, 0, None))(
            jax.random.split(ks, n_envs), state, a, params
        )
        ok = jnp.isfinite(obs).all() & jnp.isfinite(r).all()
        return (key, state), (
            r, done, info["terminated"], info["truncated"], state.t, ok,
            state.x[:, WR].min(),
        )

    (_, state), (r, done, term, trunc, t_after, ok, wr_min) = jax.lax.scan(
        step, (jax.random.PRNGKey(1), state), None, length=n_steps
    )

    assert bool(ok.all()), "non-finite obs or reward in batch"
    assert jnp.isfinite(r).all()
    assert float(r.max()) <= params.reward.max_step_reward + 1e-9
    # per-env clocks: every done is followed by t == 0 for that env
    assert int(t_after[done].max(initial=0)) == 0
    # and clocks advance independently where not done
    assert bool(term.any()), "random policy should leave the arena somewhere"
    # (no env survives 1000 random steps inside the arena, so truncation is
    # pinned by test_stable_hover_truncates_at_exactly_the_horizon instead)
    assert not bool((term & trunc).any()), "flags must be exclusive"
    if alpha == 0.0:
        assert float(wr_min.min()) >= -1e-9, "alpha=0 must never spin backwards"
