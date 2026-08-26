"""PPO, end-to-end jitted, derived from the purejaxrl pattern.

The whole training run -- rollouts, GAE, minibatch updates, metrics -- is one
compiled program. ``make_train`` returns a pure ``train(rng)`` that can be
``jax.vmap``ped over seeds, which is what makes the study's >=10-seeds-per-cell
reporting affordable (DECISIONS.md D1).

Two deliberate departures from stock purejaxrl:

**Truncation-aware GAE.** Stock purejaxrl treats every ``done`` alike, which
silently bootstraps the *next episode's first* observation at time-limit
boundaries. Here the TD target uses the true successor observation exposed by
the environment::

    delta_t = r_t + gamma * V(final_obs_t) * (1 - terminated_t) - V(obs_t)

``final_obs`` is the true successor even at autoreset boundaries, so a
truncated episode bootstraps its terminal state's value while a genuinely
terminated one does not. The advantage recursion still resets at every done
(no credit flows across episode boundaries). This is the mechanics D13/D22
exist for. Cost: one extra batched critic pass per rollout.

**Hover-biased actor initialisation.** The actor's final layer is
near-zero-weight with its bias set to the hover action, which is identical at
every alpha by construction of the action encoding (D7). Every configuration
therefore starts training from the same physical condition -- hovering with
exploration noise around it -- instead of free-falling until the mean output
drifts up. Without D7's encoding this trick would itself be a confound; with
it, it is the fairness control.

Hyperparameter defaults are provisional pending the Phase 3 slice; the two
properties above are not.
"""

from __future__ import annotations

import dataclasses
from typing import Any, NamedTuple, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from jax import Array

__all__ = [
    "PPOConfig",
    "ActorCritic",
    "compute_gae",
    "make_train",
    "evaluate",
    "gaussian_log_prob",
    "gaussian_entropy",
]

_LOG_2PI = 1.8378770664093453


def gaussian_log_prob(x: Array, mean: Array, log_std: Array) -> Array:
    """Diagonal Gaussian log-density, summed over the last axis."""
    z = (x - mean) / jnp.exp(log_std)
    return -0.5 * jnp.sum(z**2 + 2.0 * log_std + _LOG_2PI, axis=-1)


def gaussian_entropy(log_std: Array) -> Array:
    return jnp.sum(log_std + 0.5 * (_LOG_2PI + 1.0), axis=-1)


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs; state-independent learned log-std."""

    action_dim: int
    hidden: Sequence[int]
    action_bias: Sequence[float]  # hover action; identical across alpha (D7)
    init_log_std: float = -0.5

    @nn.compact
    def __call__(self, x: Array) -> tuple[Array, Array, Array]:
        ortho = nn.initializers.orthogonal

        a = x
        for h in self.hidden:
            a = nn.tanh(nn.Dense(h, kernel_init=ortho(jnp.sqrt(2.0)))(a))
        mean = nn.Dense(self.action_dim, kernel_init=ortho(0.01))(a)
        mean = mean + jnp.asarray(self.action_bias)

        log_std = self.param(
            "log_std",
            lambda _key, shape: jnp.full(shape, self.init_log_std),
            (self.action_dim,),
        )

        c = x
        for h in self.hidden:
            c = nn.tanh(nn.Dense(h, kernel_init=ortho(jnp.sqrt(2.0)))(c))
        value = nn.Dense(1, kernel_init=ortho(1.0))(c)

        return mean, log_std, value[..., 0]


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    """Defaults are the recipe validated on hover in Phase 3 (30M steps,
    single seed: eval return 94% of theoretical max, zero crashes, 4.5 cm
    settled error). Change them per-experiment, not here."""

    total_timesteps: int = 30_000_000
    num_envs: int = 1024
    num_steps: int = 32
    num_minibatches: int = 8
    update_epochs: int = 4
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 1e-3
    lr_floor_frac: float = 0.1  # anneal to this fraction of lr, not to zero
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = (128, 128)
    init_log_std: float = -1.0

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.batch_size

    @property
    def minibatch_size(self) -> int:
        return self.batch_size // self.num_minibatches


class Transition(NamedTuple):
    obs: Array
    action: Array
    log_prob: Array
    value: Array
    reward: Array
    terminated: Array
    done: Array
    final_obs: Array
    success: Array
    ep_return_at_done: Array  # completed-episode return where done, else 0
    ep_len_at_done: Array


def compute_gae(
    reward: Array,
    value: Array,
    next_value: Array,
    terminated: Array,
    done: Array,
    gamma: float,
    lam: float,
) -> tuple[Array, Array]:
    """Truncation-aware GAE. All inputs ``(T, N)``; returns (advantages, targets).

    ``next_value`` is V(final_obs), the value of the *true* successor state.
    Termination zeroes the bootstrap; truncation keeps it; either resets the
    advantage recursion.
    """
    delta = reward + gamma * next_value * (1.0 - terminated) - value

    def scan_fn(gae, inputs):
        d, dn = inputs
        gae = d + gamma * lam * (1.0 - dn) * gae
        return gae, gae

    _, adv = jax.lax.scan(
        scan_fn, jnp.zeros_like(delta[0]), (delta, done), reverse=True
    )
    return adv, adv + value


def make_train(config: PPOConfig, env, env_params, action_bias):
    """Build the pure ``train(rng) -> {"params", "metrics"}`` function.

    ``action_bias`` is the hover action for these env params (see module
    docstring). The returned function is jit-compatible and vmappable over
    seeds.
    """
    network = ActorCritic(
        action_dim=env.action_dim,
        hidden=tuple(config.hidden),
        action_bias=tuple(float(b) for b in action_bias),
        init_log_std=config.init_log_std,
    )

    total_grad_steps = (
        config.num_updates * config.update_epochs * config.num_minibatches
    )
    if config.anneal_lr:
        # Anneal to a floor rather than zero: annealing to zero wastes the
        # tail of the budget (approx_kl was measured collapsing to ~0 there).
        lr = optax.linear_schedule(
            config.lr, config.lr * config.lr_floor_frac, total_grad_steps
        )
    else:
        lr = config.lr
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm), optax.adam(lr, eps=1e-5)
    )

    reset_batch = jax.vmap(env.reset, (0, None))
    step_batch = jax.vmap(env.step, (0, 0, 0, None))

    def train(rng: Array) -> dict[str, Any]:
        rng, k_net, k_reset = jax.random.split(rng, 3)
        params = network.init(k_net, jnp.zeros((1, env.obs_dim)))
        train_state = TrainState.create(
            apply_fn=network.apply, params=params, tx=tx
        )

        obs, env_state = reset_batch(
            jax.random.split(k_reset, config.num_envs), env_params
        )
        ep_ret = jnp.zeros(config.num_envs)
        ep_len = jnp.zeros(config.num_envs)

        runner = (train_state, env_state, obs, ep_ret, ep_len, rng)

        def _env_step(runner, _):
            train_state, env_state, obs, ep_ret, ep_len, rng = runner
            rng, k_act, k_step = jax.random.split(rng, 3)

            mean, log_std, value = network.apply(train_state.params, obs)
            noise = jax.random.normal(k_act, mean.shape)
            action = mean + jnp.exp(log_std) * noise
            log_prob = gaussian_log_prob(action, mean, log_std)

            next_obs, env_state, reward, done, info = step_batch(
                jax.random.split(k_step, config.num_envs),
                env_state,
                action,
                env_params,
            )

            ep_ret_now = ep_ret + reward
            ep_len_now = ep_len + 1.0
            t = Transition(
                obs=obs,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=reward,
                terminated=info["terminated"].astype(jnp.float32),
                done=done.astype(jnp.float32),
                final_obs=info["final_obs"],
                success=info["success"].astype(jnp.float32),
                ep_return_at_done=jnp.where(done, ep_ret_now, 0.0),
                ep_len_at_done=jnp.where(done, ep_len_now, 0.0),
            )
            ep_ret = jnp.where(done, 0.0, ep_ret_now)
            ep_len = jnp.where(done, 0.0, ep_len_now)
            return (train_state, env_state, next_obs, ep_ret, ep_len, rng), t

        def _loss_fn(params, mb, adv, targets):
            mean, log_std, value = network.apply(params, mb.obs)
            log_prob = gaussian_log_prob(mb.action, mean, log_std)

            ratio = jnp.exp(log_prob - mb.log_prob)
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg1 = ratio * adv_n
            pg2 = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv_n
            policy_loss = -jnp.minimum(pg1, pg2).mean()

            v_clipped = mb.value + jnp.clip(
                value - mb.value, -config.clip_eps, config.clip_eps
            )
            value_loss = 0.5 * jnp.maximum(
                (value - targets) ** 2, (v_clipped - targets) ** 2
            ).mean()

            entropy = gaussian_entropy(log_std).mean()
            total = (
                policy_loss + config.vf_coef * value_loss - config.ent_coef * entropy
            )
            aux = {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "approx_kl": (mb.log_prob - log_prob).mean(),
                "clip_frac": (jnp.abs(ratio - 1.0) > config.clip_eps).mean(),
            }
            return total, aux

        def _update_step(runner, _):
            runner, traj = jax.lax.scan(
                _env_step, runner, None, length=config.num_steps
            )
            train_state, env_state, obs, ep_ret, ep_len, rng = runner

            # Value of the true successor of every transition (D22): this is
            # where truncation bootstrapping happens.
            flat_final = traj.final_obs.reshape(-1, traj.final_obs.shape[-1])
            _, _, next_value = network.apply(train_state.params, flat_final)
            next_value = next_value.reshape(config.num_steps, config.num_envs)

            adv, targets = compute_gae(
                traj.reward,
                traj.value,
                next_value,
                traj.terminated,
                traj.done,
                config.gamma,
                config.gae_lambda,
            )

            batch = jax.tree.map(
                lambda x: x.reshape(config.batch_size, *x.shape[2:]),
                (traj, adv, targets),
            )

            def _update_epoch(carry, _):
                train_state, rng = carry
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, config.batch_size)
                shuffled = jax.tree.map(lambda x: x[perm], batch)
                minibatches = jax.tree.map(
                    lambda x: x.reshape(
                        config.num_minibatches, config.minibatch_size, *x.shape[1:]
                    ),
                    shuffled,
                )

                def _update_minibatch(train_state, mb):
                    mb_traj, mb_adv, mb_targets = mb
                    (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                        train_state.params, mb_traj, mb_adv, mb_targets
                    )
                    return train_state.apply_gradients(grads=grads), aux

                train_state, aux = jax.lax.scan(
                    _update_minibatch, train_state, minibatches
                )
                return (train_state, rng), aux

            (train_state, rng), aux = jax.lax.scan(
                _update_epoch, (train_state, rng), None, length=config.update_epochs
            )

            n_eps = traj.done.sum()
            safe_n = jnp.maximum(n_eps, 1.0)
            metrics = {
                "ep_return": traj.ep_return_at_done.sum() / safe_n,
                "ep_len": traj.ep_len_at_done.sum() / safe_n,
                "n_episodes": n_eps,
                "term_frac": traj.terminated.sum() / safe_n,
                "success_frac": traj.success.sum() / safe_n,
                "reward_mean": traj.reward.mean(),
                **jax.tree.map(jnp.mean, aux),
            }
            runner = (train_state, env_state, obs, ep_ret, ep_len, rng)
            return runner, metrics

        runner, metrics = jax.lax.scan(
            _update_step, runner, None, length=config.num_updates
        )
        train_state = runner[0]
        return {"params": train_state.params, "metrics": metrics}

    return train, network


def evaluate(env, env_params, network, params, rng, num_envs: int = 128,
             act_fn=None):
    """Deterministic evaluation: mean action, no exploration, episodes masked
    after their first done so autoreset cannot contaminate the statistics.

    ``act_fn(params, obs) -> action`` overrides the default (the ActorCritic
    mean head), letting SAC/TD3 actors and other policies share this exact
    measurement path.
    """
    if act_fn is None:
        act_fn = lambda p_, o_: network.apply(p_, o_)[0]
    horizon = int(env_params.horizon)

    @jax.jit
    def _run(rng):
        k_reset, k_run = jax.random.split(rng)
        obs, state = jax.vmap(env.reset, (0, None))(
            jax.random.split(k_reset, num_envs), env_params
        )

        def step(carry, _):
            rng, obs, state, ret, length, alive, crashed, succeeded, cap_v = carry
            rng, k = jax.random.split(rng)
            action = act_fn(params, obs)
            obs, state, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
                jax.random.split(k, num_envs), state, action, env_params
            )
            ret = ret + r * alive
            length = length + alive
            first = alive > 0.5
            succeeded = succeeded | (info["success"] & first)
            cap_v = cap_v + jnp.where(info["success"] & first,
                                      info["capture_speed"], 0.0)
            crashed = crashed | (info["terminated"] & ~info["success"] & first)
            # position error of the true successor state, in metres
            pos_err = (
                jnp.linalg.norm(info["final_obs"][:, :3], axis=-1)
                * env_params.term.pos
            )
            out = (pos_err, alive)
            alive = alive * (1.0 - done)
            return (
                rng, obs, state, ret, length, alive, crashed, succeeded, cap_v
            ), out

        init = (
            k_run,
            obs,
            state,
            jnp.zeros(num_envs),
            jnp.zeros(num_envs),
            jnp.ones(num_envs),
            jnp.zeros(num_envs, bool),
            jnp.zeros(num_envs, bool),
            jnp.zeros(num_envs),
        )
        (_, _, _, ret, length, _, crashed, succeeded, cap_v), (
            pos_err, alive
        ) = jax.lax.scan(step, init, None, length=horizon)
        return ret, length, crashed, succeeded, cap_v, pos_err, alive

    ret, length, crashed, succeeded, cap_v, pos_err, alive = jax.tree.map(
        jnp.asarray, _run(rng)
    )
    ok = ~crashed
    # settled error: mean over the last tenth of the horizon, uncrashed envs
    tail = slice(int(0.9 * horizon), None)
    settled = jnp.where(
        ok.any(),
        (pos_err[tail] * alive[tail]).sum() / jnp.maximum(alive[tail].sum(), 1.0),
        jnp.nan,
    )
    n_succ = jnp.maximum(succeeded.sum(), 1.0)
    return {
        "return_mean": float(ret.mean()),
        "return_iqm": float(
            jnp.mean(jnp.sort(ret)[num_envs // 4 : (3 * num_envs) // 4])
        ),
        "ep_len_mean": float(length.mean()),
        "crash_frac": float(crashed.mean()),
        "success_frac": float(succeeded.mean()),
        "capture_speed_mean": float(cap_v.sum() / n_succ),
        "settled_pos_err": float(settled),
    }
