"""Soft Actor-Critic, end-to-end jitted, seeds vmappable.

Same in-tree philosophy as the PPO (D23): the exact update rule used for the
paper is auditable, and the whole run -- env steps, replay, updates, metrics
-- is one compiled program. Parallel-env variant: each iteration steps
``num_envs`` environments once and then performs ``updates_per_step``
gradient updates, so the update-to-data ratio is
``updates_per_step / num_envs`` per sample.

Carried-over correctness points:

* Replay stores ``final_obs`` as the successor and bootstraps with
  ``1 - terminated`` (truncation bootstraps, termination does not) -- see
  ``common.py``.
* The actor is a tanh-squashed Gaussian whose pre-squash mean is initialised
  at ``atanh(hover_action)``: the same physical starting condition at every
  alpha, exactly as the PPO's hover-biased init (D23), so the off-policy rows
  of the study share the fairness control.

Entropy temperature is learned against a target of ``-action_dim``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState
from jax import Array

from .common import MLP, Transition, buffer_add, buffer_init, buffer_sample, polyak

__all__ = ["SACConfig", "SACActor", "make_train_sac", "sac_act"]

_LOG_STD_MIN, _LOG_STD_MAX = -5.0, 2.0
_LOG_2 = 0.6931471805599453


class SACActor(nn.Module):
    action_dim: int
    hidden: Sequence[int]
    action_bias: Sequence[float]  # hover action in [-1, 1]; pre-squash atanh

    @nn.compact
    def __call__(self, x: Array) -> tuple[Array, Array]:
        trunk = MLP(self.hidden, 2 * self.action_dim, out_scale=0.01)(x)
        mean, log_std = jnp.split(trunk, 2, axis=-1)
        mean = mean + jnp.arctanh(jnp.asarray(self.action_bias))
        log_std = jnp.clip(log_std, _LOG_STD_MIN, _LOG_STD_MAX) - 1.0
        return mean, log_std


class DoubleCritic(nn.Module):
    hidden: Sequence[int]

    @nn.compact
    def __call__(self, obs: Array, action: Array) -> tuple[Array, Array]:
        x = jnp.concatenate([obs, action], axis=-1)
        q1 = MLP(self.hidden, 1)(x)[..., 0]
        q2 = MLP(self.hidden, 1)(x)[..., 0]
        return q1, q2


def _squash(mean: Array, log_std: Array, key: Array) -> tuple[Array, Array]:
    """Sample a tanh-squashed action and its log-density."""
    std = jnp.exp(log_std)
    z = mean + std * jax.random.normal(key, mean.shape)
    action = jnp.tanh(z)
    logp_z = -0.5 * jnp.sum(
        ((z - mean) / std) ** 2 + 2.0 * log_std + jnp.log(2.0 * jnp.pi), axis=-1
    )
    # log|d tanh/dz| summed, in the numerically stable softplus form
    correction = jnp.sum(
        2.0 * (_LOG_2 - z - jax.nn.softplus(-2.0 * z)), axis=-1
    )
    return action, logp_z - correction


def sac_act(actor: SACActor):
    """Deterministic action for evaluation: tanh of the mean."""

    def act(params, obs):
        mean, _ = actor.apply(params, obs)
        return jnp.tanh(mean)

    return act


@dataclasses.dataclass(frozen=True)
class SACConfig:
    total_timesteps: int = 2_000_000
    num_envs: int = 128
    buffer_size: int = 500_000
    batch_size: int = 256
    updates_per_step: int = 8  # per env-step-batch of num_envs transitions
    learning_starts: int = 20_000  # env steps before updates begin
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    hidden: tuple[int, ...] = (128, 128)

    @property
    def num_iters(self) -> int:
        return self.total_timesteps // self.num_envs


@struct.dataclass
class SACState:
    actor: TrainState
    critic: TrainState
    critic_target: Any
    log_alpha: TrainState


def make_train_sac(config: SACConfig, env, env_params, action_bias):
    actor = SACActor(
        action_dim=env.action_dim,
        hidden=tuple(config.hidden),
        action_bias=tuple(float(b) for b in action_bias),
    )
    critic = DoubleCritic(hidden=tuple(config.hidden))
    target_entropy = -float(env.action_dim)

    reset_batch = jax.vmap(env.reset, (0, None))
    step_batch = jax.vmap(env.step, (0, 0, 0, None))

    def train(rng: Array) -> dict[str, Any]:
        rng, k_a, k_c, k_reset = jax.random.split(rng, 4)
        dummy_obs = jnp.zeros((1, env.obs_dim))
        dummy_act = jnp.zeros((1, env.action_dim))

        tx = lambda: optax.adam(config.lr)
        actor_ts = TrainState.create(
            apply_fn=actor.apply, params=actor.init(k_a, dummy_obs), tx=tx()
        )
        critic_ts = TrainState.create(
            apply_fn=critic.apply,
            params=critic.init(k_c, dummy_obs, dummy_act),
            tx=tx(),
        )
        log_alpha_ts = TrainState.create(
            apply_fn=None, params={"log_alpha": jnp.zeros(())}, tx=tx()
        )
        state = SACState(
            actor=actor_ts,
            critic=critic_ts,
            critic_target=critic_ts.params,
            log_alpha=log_alpha_ts,
        )

        buf = buffer_init(config.buffer_size, env.obs_dim, env.action_dim)
        obs, env_state = reset_batch(
            jax.random.split(k_reset, config.num_envs), env_params
        )
        ep_ret = jnp.zeros(config.num_envs)
        ep_len = jnp.zeros(config.num_envs)

        def update(state: SACState, batch: Transition, key: Array):
            alpha = jnp.exp(state.log_alpha.params["log_alpha"])
            k1, k2 = jax.random.split(key)

            next_a, next_logp = _squash(
                *actor.apply(state.actor.params, batch.next_obs), k1
            )
            q1_t, q2_t = critic.apply(
                state.critic_target, batch.next_obs, next_a
            )
            target = batch.reward + config.gamma * (1.0 - batch.terminated) * (
                jnp.minimum(q1_t, q2_t) - alpha * next_logp
            )

            def critic_loss(cp):
                q1, q2 = critic.apply(cp, batch.obs, batch.action)
                return ((q1 - target) ** 2 + (q2 - target) ** 2).mean(), (
                    q1.mean()
                )

            (c_loss, q_mean), c_grads = jax.value_and_grad(
                critic_loss, has_aux=True
            )(state.critic.params)
            critic_ts = state.critic.apply_gradients(grads=c_grads)

            def actor_loss(ap):
                a, logp = _squash(*actor.apply(ap, batch.obs), k2)
                q1, q2 = critic.apply(critic_ts.params, batch.obs, a)
                return (alpha * logp - jnp.minimum(q1, q2)).mean(), logp.mean()

            (a_loss, logp_mean), a_grads = jax.value_and_grad(
                actor_loss, has_aux=True
            )(state.actor.params)
            actor_ts = state.actor.apply_gradients(grads=a_grads)

            def alpha_loss(lp):
                return -(
                    lp["log_alpha"] * (logp_mean + target_entropy)
                ).mean()

            al_grads = jax.grad(alpha_loss)(state.log_alpha.params)
            log_alpha_ts = state.log_alpha.apply_gradients(grads=al_grads)

            new_state = SACState(
                actor=actor_ts,
                critic=critic_ts,
                critic_target=polyak(
                    state.critic_target, critic_ts.params, config.tau
                ),
                log_alpha=log_alpha_ts,
            )
            aux = {
                "critic_loss": c_loss,
                "actor_loss": a_loss,
                "q_mean": q_mean,
                "alpha": alpha,
                "entropy": -logp_mean,
            }
            return new_state, aux

        def iteration(carry, it):
            state, buf, obs, env_state, ep_ret, ep_len, rng = carry
            rng, k_act, k_step, k_upd = jax.random.split(rng, 4)

            a, _ = _squash(*actor.apply(state.actor.params, obs), k_act)
            next_obs, env_state, r, done, info = step_batch(
                jax.random.split(k_step, config.num_envs), env_state, a,
                env_params,
            )
            buf = buffer_add(
                buf,
                Transition(
                    obs=obs,
                    action=a,
                    reward=r,
                    next_obs=info["final_obs"],
                    terminated=info["terminated"].astype(jnp.float32)
                    * (1.0 - info["truncated"].astype(jnp.float32)),
                ),
            )

            ep_ret_now = ep_ret + r
            ep_len_now = ep_len + 1.0
            ret_at_done = jnp.where(done, ep_ret_now, 0.0)
            len_at_done = jnp.where(done, ep_len_now, 0.0)
            succ = info["success"].astype(jnp.float32)
            ep_ret = jnp.where(done, 0.0, ep_ret_now)
            ep_len = jnp.where(done, 0.0, ep_len_now)

            do_update = (it + 1) * config.num_envs >= config.learning_starts

            def run_updates(state):
                def body(st, key):
                    k_s, k_u = jax.random.split(key)
                    batch = buffer_sample(buf, k_s, config.batch_size)
                    return update(st, batch, k_u)

                return jax.lax.scan(
                    body, state,
                    jax.random.split(k_upd, config.updates_per_step),
                )

            def skip_updates(state):
                aux = {
                    "critic_loss": jnp.zeros(config.updates_per_step),
                    "actor_loss": jnp.zeros(config.updates_per_step),
                    "q_mean": jnp.zeros(config.updates_per_step),
                    "alpha": jnp.full(
                        config.updates_per_step,
                        jnp.exp(state.log_alpha.params["log_alpha"]),
                    ),
                    "entropy": jnp.zeros(config.updates_per_step),
                }
                return state, aux

            state, aux = jax.lax.cond(
                do_update, run_updates, skip_updates, state
            )

            n_eps = jnp.maximum(done.sum(), 1.0)
            metrics = {
                "ep_return": ret_at_done.sum() / n_eps,
                "ep_len": len_at_done.sum() / n_eps,
                "n_episodes": done.sum().astype(jnp.float32),
                "success_frac": succ.sum() / n_eps,
                **jax.tree.map(jnp.mean, aux),
            }
            return (state, buf, next_obs, env_state, ep_ret, ep_len,
                    rng), metrics

        carry = (state, buf, obs, env_state, ep_ret, ep_len, rng)
        carry, metrics = jax.lax.scan(
            iteration, carry, jnp.arange(config.num_iters)
        )
        state = carry[0]
        return {"actor_params": state.actor.params, "metrics": metrics}

    return train, actor
