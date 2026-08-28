"""Phase 3: PPO machinery.

The load-bearing test is the truncation/termination split in GAE
(``test_truncation_bootstraps_and_termination_does_not``): it pins the exact
reason the environment exposes ``final_obs`` and separate flags. Stock
purejaxrl fails that property -- it bootstraps the next episode's first
observation at every time limit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.algos.ppo import (
    ActorCritic,
    PPOConfig,
    compute_gae,
    evaluate,
    gaussian_entropy,
    gaussian_log_prob,
    make_train,
)
from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.params import hover_omega
from bdquad.envs import HOVER, QuadEnv, default_env_params

ENV = QuadEnv(HOVER)


def tiny_config(**kw):
    base = dict(
        total_timesteps=8 * 64 * 16,  # 8 updates
        num_envs=64,
        num_steps=16,
        num_minibatches=4,
        update_epochs=2,
        init_log_std=-1.0,
    )
    base.update(kw)
    return PPOConfig(**base)


def make(alpha=1.0, **kw):
    params = default_env_params(alpha=alpha)
    bias = hover_action(hover_omega(params.body, params.act), params.act)
    cfg = tiny_config(**kw)
    train, net = make_train(cfg, ENV, params, bias)
    return cfg, params, bias, train, net


# ------------------------------------------------------------------ gaussian

def test_gaussian_log_prob_matches_scipy_formula():
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(k1, (32, 4))
    mean = jax.random.normal(k2, (32, 4)) * 0.3
    log_std = jnp.array([-1.0, -0.5, 0.0, 0.3])
    got = gaussian_log_prob(x, mean, log_std)
    std = np.exp(np.asarray(log_std))
    want = np.sum(
        -0.5 * ((np.asarray(x) - np.asarray(mean)) / std) ** 2
        - np.log(std) - 0.5 * np.log(2 * np.pi),
        axis=-1,
    )
    assert np.allclose(np.asarray(got), want, atol=1e-6)


def test_gaussian_entropy_matches_closed_form():
    log_std = jnp.array([-1.0, 0.0, 0.5])
    want = np.sum(np.asarray(log_std) + 0.5 * np.log(2 * np.pi * np.e))
    assert np.allclose(float(gaussian_entropy(log_std)), want, atol=1e-6)


# ----------------------------------------------------------------------- GAE

def _gae_reference(reward, value, next_value, terminated, done, gamma, lam):
    """Slow per-env python loop, written independently of the scan version."""
    T, N = reward.shape
    adv = np.zeros((T, N))
    for n in range(N):
        running = 0.0
        for t in reversed(range(T)):
            delta = (
                reward[t, n]
                + gamma * next_value[t, n] * (1.0 - terminated[t, n])
                - value[t, n]
            )
            running = delta + gamma * lam * (1.0 - done[t, n]) * running
            adv[t, n] = running
    return adv, adv + value


def test_gae_matches_reference_loop():
    rng = np.random.default_rng(0)
    T, N = 40, 8
    reward = rng.normal(size=(T, N))
    value = rng.normal(size=(T, N))
    next_value = rng.normal(size=(T, N))
    done = (rng.random((T, N)) < 0.15).astype(float)
    # terminated is a subset of done
    terminated = done * (rng.random((T, N)) < 0.5)

    adv, targets = compute_gae(
        *map(jnp.asarray, (reward, value, next_value, terminated, done)),
        gamma=0.99, lam=0.95,
    )
    adv_ref, targets_ref = _gae_reference(
        reward, value, next_value, terminated, done, 0.99, 0.95
    )
    assert np.allclose(np.asarray(adv), adv_ref, atol=1e-10)
    assert np.allclose(np.asarray(targets), targets_ref, atol=1e-10)


def test_truncation_bootstraps_and_termination_does_not():
    """Identical trajectories, one truncated and one terminated at the end:
    the advantage must differ by exactly gamma * V(final_obs)."""
    gamma, lam = 0.99, 0.95
    reward = jnp.array([[1.0], [1.0]])
    value = jnp.zeros((2, 1))
    v_final = 5.0
    next_value = jnp.array([[0.0], [v_final]])
    done = jnp.array([[0.0], [1.0]])

    adv_term, _ = compute_gae(
        reward, value, next_value, jnp.array([[0.0], [1.0]]), done, gamma, lam
    )
    adv_trunc, _ = compute_gae(
        reward, value, next_value, jnp.array([[0.0], [0.0]]), done, gamma, lam
    )
    boot = gamma * v_final
    assert np.isclose(float(adv_trunc[1, 0] - adv_term[1, 0]), boot, atol=1e-6)
    # and it propagates one step back through the lambda recursion
    assert np.isclose(
        float(adv_trunc[0, 0] - adv_term[0, 0]), gamma * lam * boot, atol=1e-6
    )


def test_advantage_does_not_flow_across_episode_boundaries():
    """A huge delta after a done must not leak into the previous episode."""
    gamma, lam = 0.99, 0.95
    reward = jnp.array([[0.0], [1000.0]])
    value = jnp.zeros((2, 1))
    next_value = jnp.zeros((2, 1))
    done = jnp.array([[1.0], [0.0]])  # boundary after step 0
    adv, _ = compute_gae(
        reward, value, next_value, jnp.zeros((2, 1)), done, gamma, lam
    )
    assert float(adv[0, 0]) == 0.0  # nothing from the 1000 leaks back


# ------------------------------------------------------------------- network

def test_actor_initialises_at_the_hover_action():
    """D7's payoff: the untrained mean action is the hover action, for any
    observation, at every alpha -- the shared physical starting condition."""
    _, params, bias, _, net = make()
    p0 = net.init(jax.random.PRNGKey(0), jnp.zeros((1, ENV.obs_dim)))
    obs = jax.random.normal(jax.random.PRNGKey(1), (128, ENV.obs_dim))
    mean, log_std, value = net.apply(p0, obs)
    assert float(jnp.abs(mean - jnp.asarray(bias)).max()) < 0.05
    assert np.allclose(np.asarray(log_std), -1.0)


# ------------------------------------------------------------------ training

def test_train_runs_jitted_with_finite_metrics_and_is_deterministic():
    cfg, _, _, train, _ = make()
    out1 = jax.jit(train)(jax.random.PRNGKey(3))
    out2 = jax.jit(train)(jax.random.PRNGKey(3))
    m = out1["metrics"]
    assert m["ep_return"].shape == (cfg.num_updates,)
    for k, v in m.items():
        assert bool(jnp.isfinite(v).all()), f"non-finite metric {k}"
    assert jnp.array_equal(m["ep_return"], out2["metrics"]["ep_return"])


def test_train_vmaps_over_seeds_and_seeds_differ():
    cfg, _, _, train, _ = make()
    seeds = jax.random.split(jax.random.PRNGKey(4), 2)
    out = jax.jit(jax.vmap(train))(seeds)
    assert out["metrics"]["ep_return"].shape == (2, cfg.num_updates)
    assert not jnp.array_equal(
        out["metrics"]["ep_return"][0], out["metrics"]["ep_return"][1]
    )


@pytest.mark.slow
def test_short_training_improves_episode_length():
    """A weak but reliable learning signal at a tiny budget: the policy
    survives visibly longer than at initialisation. Full learning is the
    gate script's job, not the test suite's."""
    cfg, env_params, bias, train, net = make(
        total_timesteps=250 * 256 * 16 // 10,  # ~100k steps
        num_envs=256,
        num_steps=16,
        num_minibatches=8,
        update_epochs=4,
    )
    out = jax.jit(train)(jax.random.PRNGKey(5))
    ep_len = np.asarray(out["metrics"]["ep_len"])
    first, last = ep_len[:3].mean(), ep_len[-3:].mean()
    assert last > first * 1.3, f"no survival improvement: {first:.0f} -> {last:.0f}"


def test_evaluate_reports_the_untrained_policy_honestly():
    """The untrained policy is a constant action at an unstable equilibrium;
    it must crash from randomised inits, and evaluate must say so."""
    _, env_params, bias, _, net = make()
    p0 = net.init(jax.random.PRNGKey(0), jnp.zeros((1, ENV.obs_dim)))
    ev = evaluate(ENV, env_params, net, p0, jax.random.PRNGKey(1), num_envs=32)
    assert ev["crash_frac"] > 0.9
    assert ev["ep_len_mean"] < env_params.horizon / 2
    assert np.isfinite(ev["return_mean"])
