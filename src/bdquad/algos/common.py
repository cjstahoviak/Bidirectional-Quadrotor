"""Shared off-policy machinery: replay buffer and MLP blocks.

**The truncation rule, replay edition** (companion to the PPO note, D22/D29):
the stored ``next_obs`` of every transition is the environment's
``final_obs`` -- the *true successor* -- never the autoreset observation, and
``terminated`` stores true termination only (a truncated episode's last
transition bootstraps; a terminated one does not). Get either wrong and the
critic learns values across episode boundaries: with autoreset obs as
``next_obs`` the target for a crash step is the value of a *freshly reset*
state, which is systematically optimistic.

The buffer is a fixed-capacity pytree carried through the jit-compiled
training scan; inserts are batched scatters at a circular pointer. Note that
``vmap`` over seeds replicates the buffer per seed -- size it accordingly.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

__all__ = ["Transition", "ReplayBuffer", "buffer_init", "buffer_add",
           "buffer_sample", "MLP", "polyak"]


class Transition(NamedTuple):
    obs: Array
    action: Array
    reward: Array
    next_obs: Array  # final_obs: the TRUE successor (see module docstring)
    terminated: Array  # true termination only; truncation stays 0


@struct.dataclass
class ReplayBuffer:
    data: Transition  # each leaf (capacity, ...)
    ptr: Array  # () int32, next write position
    size: Array  # () int32, valid rows


def buffer_init(capacity: int, obs_dim: int, act_dim: int) -> ReplayBuffer:
    data = Transition(
        obs=jnp.zeros((capacity, obs_dim)),
        action=jnp.zeros((capacity, act_dim)),
        reward=jnp.zeros((capacity,)),
        next_obs=jnp.zeros((capacity, obs_dim)),
        terminated=jnp.zeros((capacity,)),
    )
    return ReplayBuffer(
        data=data, ptr=jnp.zeros((), jnp.int32), size=jnp.zeros((), jnp.int32)
    )


def buffer_add(buf: ReplayBuffer, batch: Transition) -> ReplayBuffer:
    """Insert a batch of N transitions at the circular pointer."""
    n = batch.reward.shape[0]
    capacity = buf.data.reward.shape[0]
    idx = (buf.ptr + jnp.arange(n)) % capacity
    data = jax.tree.map(lambda big, new: big.at[idx].set(new), buf.data, batch)
    return ReplayBuffer(
        data=data,
        ptr=(buf.ptr + n) % capacity,
        size=jnp.minimum(buf.size + n, capacity),
    )


def buffer_sample(buf: ReplayBuffer, key: Array, batch_size: int) -> Transition:
    idx = jax.random.randint(key, (batch_size,), 0, jnp.maximum(buf.size, 1))
    return jax.tree.map(lambda x: x[idx], buf.data)


class MLP(nn.Module):
    """Tanh MLP trunk with orthogonal init, matching the PPO networks."""

    hidden: Sequence[int]
    out_dim: int
    out_scale: float = 1.0

    @nn.compact
    def __call__(self, x: Array) -> Array:
        ortho = nn.initializers.orthogonal
        for h in self.hidden:
            x = nn.tanh(nn.Dense(h, kernel_init=ortho(jnp.sqrt(2.0)))(x))
        return nn.Dense(self.out_dim, kernel_init=ortho(self.out_scale))(x)


def polyak(target_params, online_params, tau: float):
    return jax.tree.map(
        lambda t, o: (1.0 - tau) * t + tau * o, target_params, online_params
    )
