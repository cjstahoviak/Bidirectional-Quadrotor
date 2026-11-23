"""Phase 5: off-policy machinery (replay buffer, SAC, TD3).

The load-bearing property is the replay edition of the truncation rule: the
stored successor is ``final_obs`` and the stored ``terminated`` flag excludes
truncation, so targets bootstrap across time limits but never across true
terminals (D29). The rest pins the shared fairness control (hover-biased
actors at every alpha) and that both trainers run jitted, deterministically,
and vmapped over seeds.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.algos.common import (
    Transition,
    buffer_add,
    buffer_init,
    buffer_sample,
)
from bdquad.algos.sac import SACActor, SACConfig, _squash, make_train_sac, sac_act
from bdquad.algos.td3 import TD3Actor, TD3Config, make_train_td3, td3_act
from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.envs import HOVER, QuadEnv, default_env_params
from bdquad.envs.types import InitBounds

ENV = QuadEnv(HOVER)


def _bias():
    p = default_env_params()
    return p, hover_action(hover_omega(p.body, p.act), p.act)


def _batch(n, seed=0, obs_dim=3, act_dim=2):
    rng = np.random.default_rng(seed)
    return Transition(
        obs=jnp.asarray(rng.normal(size=(n, obs_dim))),
        action=jnp.asarray(rng.normal(size=(n, act_dim))),
        reward=jnp.asarray(rng.normal(size=(n,))),
        next_obs=jnp.asarray(rng.normal(size=(n, obs_dim))),
        terminated=jnp.asarray((rng.random(n) < 0.3).astype(float)),
    )


# ------------------------------------------------------------------ buffer

def test_buffer_inserts_and_wraps_circularly():
    buf = buffer_init(capacity=10, obs_dim=3, act_dim=2)
    b1 = _batch(6, seed=1)
    b2 = _batch(6, seed=2)
    buf = buffer_add(buf, b1)
    assert int(buf.size) == 6 and int(buf.ptr) == 6
    buf = buffer_add(buf, b2)
    assert int(buf.size) == 10 and int(buf.ptr) == 2
    # rows 6..9 hold b2[0..3]; rows 0..1 hold b2[4..5]; rows 2..5 still b1[2..5]
    assert jnp.allclose(buf.data.obs[6:10], b2.obs[0:4])
    assert jnp.allclose(buf.data.obs[0:2], b2.obs[4:6])
    assert jnp.allclose(buf.data.obs[2:6], b1.obs[2:6])


def test_buffer_sample_stays_within_valid_rows():
    buf = buffer_init(capacity=100, obs_dim=3, act_dim=2)
    buf = buffer_add(buf, _batch(7, seed=3))
    valid = np.asarray(buf.data.obs[:7])
    s = buffer_sample(buf, jax.random.PRNGKey(0), 256)
    for row in np.asarray(s.obs):
        assert any(np.allclose(row, v) for v in valid)


def test_stored_terminated_flag_excludes_truncation():
    """A truncated episode's final transition must bootstrap (flag 0);
    a crashed one must not (flag 1). Exercised through the real env."""
    p = default_env_params().replace(
        horizon=3,
        init=InitBounds(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    _, state = ENV.reset(jax.random.PRNGKey(0), p)
    a = state.prev_action
    for i in range(3):
        _, state, _, done, info = ENV.step(jax.random.PRNGKey(i), state, a, p)
    assert bool(done) and bool(info["truncated"]) and not bool(info["terminated"])
    stored = float(info["terminated"]) * (1.0 - float(info["truncated"]))
    assert stored == 0.0  # bootstraps

    _, state = ENV.reset(jax.random.PRNGKey(1), p)
    state = state.replace(x=state.x.at[0].set(100.0))
    _, _, _, done, info = ENV.step(jax.random.PRNGKey(9), state, a, p)
    assert bool(done) and bool(info["terminated"])
    stored = float(info["terminated"]) * (1.0 - float(info["truncated"]))
    assert stored == 1.0  # no bootstrap


# ------------------------------------------------------------------ actors

def test_sac_squash_log_prob_matches_numerical_density():
    """Change of variables: logp(a) = logp_z(z) - log|d tanh/dz|."""
    mean = jnp.array([[0.3, -0.5]])
    log_std = jnp.array([[-1.0, -0.3]])
    a, logp = _squash(mean, log_std, jax.random.PRNGKey(0))
    z = jnp.arctanh(a)
    std = jnp.exp(log_std)
    logp_z = -0.5 * jnp.sum(
        ((z - mean) / std) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi), axis=-1
    )
    jac = jnp.sum(jnp.log(1.0 - a**2), axis=-1)
    assert jnp.abs(logp - (logp_z - jac)).max() < 1e-6
    assert float(jnp.abs(a).max()) < 1.0


@pytest.mark.parametrize("kind", ["sac", "td3"])
def test_actors_initialise_at_the_hover_action(kind):
    """The off-policy rows share the PPO's fairness control (D23): the
    untrained deterministic action is the hover action at every alpha."""
    p, bias = _bias()
    if kind == "sac":
        actor = SACActor(action_dim=4, hidden=(64, 64),
                         action_bias=tuple(float(b) for b in bias))
        act = sac_act(actor)
    else:
        actor = TD3Actor(action_dim=4, hidden=(64, 64),
                         action_bias=tuple(float(b) for b in bias))
        act = td3_act(actor)
    params = actor.init(jax.random.PRNGKey(0), jnp.zeros((1, ENV.obs_dim)))
    obs = jax.random.normal(jax.random.PRNGKey(1), (64, ENV.obs_dim))
    a = act(params, obs)
    assert float(jnp.abs(a - jnp.asarray(bias)).max()) < 0.05


# ---------------------------------------------------------------- training

def _tiny(kind):
    p, bias = _bias()
    # The run is 30 steps per env. With no attitude termination (D34) no
    # episode ends that early on its own, so the horizon is shortened to make
    # episodes truncate inside the run and populate the episode statistics.
    p = p.replace(horizon=10)
    kw = dict(total_timesteps=64 * 30, num_envs=64, buffer_size=8_000,
              learning_starts=640, updates_per_step=2, batch_size=128)
    if kind == "sac":
        cfg = SACConfig(**kw)
        return make_train_sac(cfg, ENV, p, bias), cfg
    cfg = TD3Config(**kw)
    return make_train_td3(cfg, ENV, p, bias), cfg


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["sac", "td3"])
def test_train_runs_jitted_finite_and_deterministic(kind):
    (train, _), cfg = _tiny(kind)
    out1 = jax.jit(train)(jax.random.PRNGKey(3))
    out2 = jax.jit(train)(jax.random.PRNGKey(3))
    for k, v in out1["metrics"].items():
        assert v.shape == (cfg.num_iters,)
        assert bool(jnp.isfinite(v).all()), f"non-finite {k}"
    assert float(out1["metrics"]["n_episodes"].sum()) > 0  # not vacuous
    assert jnp.array_equal(out1["metrics"]["ep_return"],
                           out2["metrics"]["ep_return"])


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["sac", "td3"])
def test_train_vmaps_over_seeds(kind):
    (train, _), cfg = _tiny(kind)
    out = jax.jit(jax.vmap(train))(jax.random.split(jax.random.PRNGKey(4), 2))
    assert out["metrics"]["ep_return"].shape == (2, cfg.num_iters)
    assert float(out["metrics"]["n_episodes"].sum()) > 0  # not vacuous
    assert not jnp.array_equal(out["metrics"]["ep_return"][0],
                               out["metrics"]["ep_return"][1])
