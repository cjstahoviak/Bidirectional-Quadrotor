"""Hover: hold a fixed setpoint from a randomised initial state.

The target sits at the origin with zero velocity. Because observations are
relative (error to target), a fixed origin target with randomised initial
position is equivalent to a randomised target with fixed initial position;
the simpler choice is taken. No task-specific observation block is needed --
the target's motion (none) is fully captured by the shared error terms.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct
from jax import Array

from ..types import EnvParams, Task

__all__ = ["HoverTaskState", "HOVER"]


@struct.dataclass
class HoverTaskState:
    target_pos: Array
    target_vel: Array


def _reset(key: Array, params: EnvParams) -> HoverTaskState:
    del key, params
    return HoverTaskState(target_pos=jnp.zeros(3), target_vel=jnp.zeros(3))


def _step(task_state: HoverTaskState, x: Array, params: EnvParams) -> HoverTaskState:
    del x, params
    return task_state


def _obs(task_state: HoverTaskState, x: Array) -> Array:
    del task_state
    return jnp.zeros((0,), dtype=x.dtype)


HOVER = Task(name="hover", reset=_reset, step=_step, obs=_obs, obs_dim=0)
