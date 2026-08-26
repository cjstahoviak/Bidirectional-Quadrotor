"""Twin Delayed DDPG (TD3), end-to-end jitted, seeds vmappable.

Same skeleton and correctness points as the SAC implementation (replay stores
``final_obs``; truncation bootstraps, termination does not; tanh actor with
the hover-bias initialisation shared across alpha). TD3-specific pieces:
deterministic actor with exploration noise, target-policy smoothing, twin
critics, delayed actor and target updates (``policy_delay``).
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
from .sac import DoubleCritic

__all__ = ["TD3Config", "TD3Actor", "make_train_td3", "td3_act"]


class TD3Actor(nn.Module):
    action_dim: int
    hidden: Sequence[int]
    action_bias: Sequence[float]

    @nn.compact
    def __call__(self, x: Array) -> Array:
        z = MLP(self.hidden, self.action_dim, out_scale=0.01)(x)
        return jnp.tanh(z + jnp.arctanh(jnp.asarray(self.action_bias)))


def td3_act(actor: TD3Actor):
    def act(params, obs):
        return actor.apply(params, obs)

    return act


@dataclasses.dataclass(frozen=True)
class TD3Config:
    total_timesteps: int = 2_000_000
    num_envs: int = 128
    buffer_size: int = 500_000
    batch_size: int = 256
    updates_per_step: int = 8
    learning_starts: int = 20_000
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    explore_noise: float = 0.15  # action-space sigma during collection
    target_noise: float = 0.2  # target policy smoothing sigma
    target_noise_clip: float = 0.5
    policy_delay: int = 2
    hidden: tuple[int, ...] = (128, 128)

    @property
    def num_iters(self) -> int:
        return self.total_timesteps // self.num_envs


@struct.dataclass
class TD3State:
    actor: TrainState
    actor_target: Any
    critic: TrainState
    critic_target: Any
    n_updates: Array  # () int32, for the delayed policy update


def make_train_td3(config: TD3Config, env, env_params, action_bias):
    actor = TD3Actor(
        action_dim=env.action_dim,
        hidden=tuple(config.hidden),
        action_bias=tuple(float(b) for b in action_bias),
    )
    critic = DoubleCritic(hidden=tuple(config.hidden))

    reset_batch = jax.vmap(env.reset, (0, None))
    step_batch = jax.vmap(env.step, (0, 0, 0, None))

    def train(rng: Array) -> dict[str, Any]:
        rng, k_a, k_c, k_reset = jax.random.split(rng, 4)
        dummy_obs = jnp.zeros((1, env.obs_dim))
        dummy_act = jnp.zeros((1, env.action_dim))

        actor_ts = TrainState.create(
            apply_fn=actor.apply,
            params=actor.init(k_a, dummy_obs),
            tx=optax.adam(config.lr),
        )
        critic_ts = TrainState.create(
            apply_fn=critic.apply,
            params=critic.init(k_c, dummy_obs, dummy_act),
            tx=optax.adam(config.lr),
        )
        state = TD3State(
            actor=actor_ts,
            actor_target=actor_ts.params,
            critic=critic_ts,
            critic_target=critic_ts.params,
            n_updates=jnp.zeros((), jnp.int32),
        )

        buf = buffer_init(config.buffer_size, env.obs_dim, env.action_dim)
        obs, env_state = reset_batch(
            jax.random.split(k_reset, config.num_envs), env_params
        )
        ep_ret = jnp.zeros(config.num_envs)
        ep_len = jnp.zeros(config.num_envs)

        def update(state: TD3State, batch: Transition, key: Array):
            noise = jnp.clip(
                config.target_noise
                * jax.random.normal(key, batch.action.shape),
                -config.target_noise_clip,
                config.target_noise_clip,
            )
            next_a = jnp.clip(
                actor.apply(state.actor_target, batch.next_obs) + noise,
                -1.0,
                1.0,
            )
            q1_t, q2_t = critic.apply(
                state.critic_target, batch.next_obs, next_a
            )
            target = batch.reward + config.gamma * (
                1.0 - batch.terminated
            ) * jnp.minimum(q1_t, q2_t)

            def critic_loss(cp):
                q1, q2 = critic.apply(cp, batch.obs, batch.action)
                return ((q1 - target) ** 2 + (q2 - target) ** 2).mean(), q1.mean()

            (c_loss, q_mean), c_grads = jax.value_and_grad(
                critic_loss, has_aux=True
            )(state.critic.params)
            critic_ts = state.critic.apply_gradients(grads=c_grads)

            def actor_loss(ap):
                a = actor.apply(ap, batch.obs)
                q1, _ = critic.apply(critic_ts.params, batch.obs, a)
                return -q1.mean()

            a_loss, a_grads = jax.value_and_grad(actor_loss)(
                state.actor.params
            )
            do_policy = (state.n_updates % config.policy_delay) == 0
            zero_grads = jax.tree.map(jnp.zeros_like, a_grads)
            actor_ts = state.actor.apply_gradients(
                grads=jax.tree.map(
                    lambda g, z: jnp.where(do_policy, g, z), a_grads, zero_grads
                )
            )
            new_actor_target = jax.tree.map(
                lambda t, o: jnp.where(
                    do_policy, (1 - config.tau) * t + config.tau * o, t
                ),
                state.actor_target,
                actor_ts.params,
            )

            new_state = TD3State(
                actor=actor_ts,
                actor_target=new_actor_target,
                critic=critic_ts,
                critic_target=polyak(
                    state.critic_target, critic_ts.params, config.tau
                ),
                n_updates=state.n_updates + 1,
            )
            aux = {
                "critic_loss": c_loss,
                "actor_loss": a_loss,
                "q_mean": q_mean,
            }
            return new_state, aux

        def iteration(carry, it):
            state, buf, obs, env_state, ep_ret, ep_len, rng = carry
            rng, k_act, k_step, k_upd = jax.random.split(rng, 4)

            a = jnp.clip(
                actor.apply(state.actor.params, obs)
                + config.explore_noise * jax.random.normal(k_act, obs.shape[:-1] + (env.action_dim,)),
                -1.0,
                1.0,
            )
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
            return (state, buf, next_obs, env_state, ep_ret, ep_len, rng), metrics

        carry = (state, buf, obs, env_state, ep_ret, ep_len, rng)
        carry, metrics = jax.lax.scan(
            iteration, carry, jnp.arange(config.num_iters)
        )
        state = carry[0]
        return {"actor_params": state.actor.params, "metrics": metrics}

    return train, actor
