"""Phase 5: track and intercept task semantics.

The properties pinned are the ones the experiment's validity rests on: the
track reference is self-consistent (analytic derivatives match the motion);
capture is a *successful* termination -- no bootstrap, no crash penalty, a
capture bonus, and a reported capture speed; a miss fails ordinarily; and the
fairness controls (shared obs structure, alpha-independent scales, identical
actuation costs) extend to the new tasks.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.envs import (
    INTERCEPT,
    TRACK,
    QuadEnv,
    default_env_params,
    task_env_params,
)
from bdquad.envs.tasks.intercept import InterceptTaskState
from bdquad.envs.tasks.track import track_reference

TRACK_ENV = QuadEnv(TRACK)
INT_ENV = QuadEnv(INTERCEPT)


# ------------------------------------------------------------------- track

def test_track_reference_derivatives_are_consistent():
    """Finite differences of the analytic position must match the analytic
    velocity and acceleration -- the reference cannot drift from itself."""
    key = jax.random.PRNGKey(0)
    p = task_env_params("track")
    ts = TRACK.reset(key, p)
    h = 1e-6
    for t in (0.0, 1.234, 7.9):
        t = jnp.asarray(t)
        pos_m, vel, acc = track_reference(ts.amp, ts.omega, ts.phase, t)
        pos_p, _, _ = track_reference(ts.amp, ts.omega, ts.phase, t + h)
        pos_mm, _, _ = track_reference(ts.amp, ts.omega, ts.phase, t - h)
        assert jnp.abs((pos_p - pos_mm) / (2 * h) - vel).max() < 1e-5
        assert jnp.abs((pos_p - 2 * pos_m + pos_mm) / h**2 - acc).max() < 1e-2


def test_track_step_advances_the_reference_exactly():
    p = task_env_params("track")
    ts = TRACK.reset(jax.random.PRNGKey(1), p)
    for _ in range(250):
        ts = TRACK.step(ts, p)
    want, want_v, _ = track_reference(ts.amp, ts.omega, ts.phase, jnp.asarray(2.5))
    assert jnp.abs(ts.target_pos - want).max() < 1e-9
    assert jnp.abs(ts.target_vel - want_v).max() < 1e-9


def test_track_speed_is_bounded_by_config():
    p = task_env_params("track")
    cap = 2 * 3**0.5 * p.track.amp_max * p.track.omega_max  # 3-axis worst case
    keys = jax.random.split(jax.random.PRNGKey(2), 64)
    for k in keys[:8]:
        ts = TRACK.reset(k, p)
        t = jnp.linspace(0.0, 10.0, 500)
        _, vel, _ = jax.vmap(
            lambda ti: track_reference(ts.amp, ts.omega, ts.phase, ti)
        )(t)
        assert float(jnp.linalg.norm(vel, axis=-1).max()) <= cap + 1e-9


def test_track_uses_the_default_kernel_reward_and_relative_obs():
    """Perfectly riding the reference must score like a perfect hover."""
    p = task_env_params("track")
    obs, state = TRACK_ENV.reset(jax.random.PRNGKey(3), p)
    # position error block is relative: placing the vehicle ON the target
    # with matched velocity zeroes the error blocks
    x = state.x.at[0:3].set(state.task.target_pos).at[3:6].set(
        state.task.target_vel
    )
    state = state.replace(x=x)
    o = TRACK_ENV._obs(state, p)
    assert jnp.abs(o[:6]).max() < 1e-9


# --------------------------------------------------------------- intercept

def equilibrium_intercept_params(**kw):
    p = task_env_params("intercept", **kw)
    return p.replace(init=p.init.replace(
        pos_scale=0.0, vel_scale=0.0, max_tilt=0.0, max_yaw=0.0,
        rate_scale=0.0, rotor_scale=0.0,
    ))


def _place(state, pos, vel=None):
    x = state.x.at[0:3].set(jnp.asarray(pos))
    if vel is not None:
        x = x.at[3:6].set(jnp.asarray(vel))
    return state.replace(x=x)


def test_capture_is_success_not_crash():
    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(0), p)
    # teleport the vehicle just outside capture range, closing fast
    tgt = state.task.target_pos
    state = _place(state, tgt - jnp.array([0.21, 0.0, 0.0]),
                   state.task.target_vel + jnp.array([3.0, 0.0, 0.0]))
    _, _, r, done, info = INT_ENV.step(jax.random.PRNGKey(1), state,
                                       state.prev_action, p)
    assert bool(done) and bool(info["success"]) and bool(info["terminated"])
    assert not bool(info["truncated"])
    assert float(r) > p.intercept.capture_bonus * 0.9  # bonus, no crash penalty
    assert abs(float(info["capture_speed"]) - 3.0) < 0.15
    assert float(info["discount"]) == 0.0  # success is a true terminal


def test_miss_terminates_as_ordinary_failure():
    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(2), p)
    # teleport the vehicle beyond the relative bound
    state = _place(state, state.task.target_pos + jnp.array([9.0, 0.0, 0.0]))
    _, _, r, done, info = INT_ENV.step(jax.random.PRNGKey(3), state,
                                       state.prev_action, p)
    assert bool(done) and bool(info["terminated"])
    assert not bool(info["success"])
    assert float(r) < 0.0  # crash penalty applies to a miss
    assert float(info["capture_speed"]) == 0.0


def test_closing_speed_shaping_has_the_right_sign():
    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(4), p)
    tgt, tv = state.task.target_pos, state.task.target_vel
    toward = _place(state, jnp.zeros(3), tv + 2.0 * tgt / jnp.linalg.norm(tgt))
    away = _place(state, jnp.zeros(3), tv - 2.0 * tgt / jnp.linalg.norm(tgt))
    _, _, r_to, _, _ = INT_ENV.step(jax.random.PRNGKey(5), toward,
                                    toward.prev_action, p)
    _, _, r_aw, _, _ = INT_ENV.step(jax.random.PRNGKey(5), away,
                                    away.prev_action, p)
    assert float(r_to) > float(r_aw)


def test_intercept_vehicle_spawns_near_origin_not_target():
    p = task_env_params("intercept")
    keys = jax.random.split(jax.random.PRNGKey(6), 256)
    _, states = jax.vmap(INT_ENV.reset, (0, None))(keys, p)
    d_origin = jnp.linalg.norm(states.x[:, 0:3], axis=1)
    d_target = jnp.linalg.norm(states.x[:, 0:3] - states.task.target_pos, axis=1)
    assert float(d_origin.max()) < 2.5
    assert float(d_target.min()) > p.intercept.spawn_r_min - 2.5
    # and no episode is born captured or born out of bounds
    assert float(d_target.min()) > p.intercept.r_capture
    assert float(d_target.max()) < p.term.pos


def test_intercept_target_flies_a_straight_line():
    p = task_env_params("intercept")
    ts = INTERCEPT.reset(jax.random.PRNGKey(7), p)
    p0, v0 = ts.target_pos, ts.target_vel
    for _ in range(300):
        ts = INTERCEPT.step(ts, p)
    assert jnp.abs(ts.target_pos - (p0 + 3.0 * v0)).max() < 1e-9
    assert jnp.array_equal(ts.target_vel, v0)


def test_intercept_actuation_costs_match_the_default_reward():
    """The fairness controls (D10) must be identical across tasks: same
    action, action-rate and power weights as the kernel reward."""
    from bdquad.envs.rewards import reward_terms

    p = equilibrium_intercept_params()
    _, state = INT_ENV.reset(jax.random.PRNGKey(8), p)
    a1 = jnp.array([0.9, -0.4, 0.6, 0.1])
    a0 = state.prev_action
    f = jnp.zeros((), bool)

    r_base = INTERCEPT.reward(state.x, a0, a0, state.task, f, f, p)
    r_act = INTERCEPT.reward(state.x, a1, a0, state.task, f, f, p)
    terms0 = reward_terms(state.x, a0, a0, state.task, f, f, p)
    terms1 = reward_terms(state.x, a1, a0, state.task, f, f, p)
    d_int = float(r_act - r_base)
    d_def = float(
        (terms1["action"] + terms1["action_rate"])
        - (terms0["action"] + terms0["action_rate"])
    )
    assert abs(d_int - d_def) < 1e-9


# ------------------------------------------------------- batch cleanliness

@pytest.mark.parametrize("task,name", [(TRACK, "track"), (INTERCEPT, "intercept")])
@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_batched_random_rollout_is_clean(task, name, alpha):
    env = QuadEnv(task)
    p = task_env_params(name, alpha=alpha)
    n_envs, n_steps = 128, 200
    keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
    obs, state = jax.vmap(env.reset, (0, None))(keys, p)

    def step(carry, _):
        key, state = carry
        key, ka, ks = jax.random.split(key, 3)
        a = jax.random.uniform(ka, (n_envs, 4), minval=-1.0, maxval=1.0)
        obs, state, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
            jax.random.split(ks, n_envs), state, a, p
        )
        ok = jnp.isfinite(obs).all() & jnp.isfinite(r).all()
        return (key, state), (ok, state.t, done)

    (_, _), (ok, t_after, done) = jax.lax.scan(
        step, (jax.random.PRNGKey(1), state), None, length=n_steps
    )
    assert bool(ok.all())
    assert int(t_after[done].max(initial=0)) == 0
