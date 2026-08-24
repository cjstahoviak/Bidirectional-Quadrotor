"""Environment parameter and state containers.

All numeric containers are ``flax.struct`` pytrees so they can be traced,
`vmap`ped and swept. ``Task`` is a plain frozen dataclass of callables -- it
selects code paths, so it is static by construction and is closed over by the
environment rather than passed through ``jit``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import jax.numpy as jnp
from flax import struct
from jax import Array

from ..dynamics.params import ActuatorParams, BodyParams, alpha_config


@struct.dataclass
class RewardWeights:
    """Weights for the controller-free reward (DESIGN.md section 5).

    Values are provisional pending the Phase 3 vertical slice; their *presence*
    is not. In particular the action and power terms are fairness controls for
    the alpha comparison (DECISIONS.md D10) and must not be zeroed to "help
    training" without recording a decision.
    """

    alive: float = 1.0
    pos: float = 0.5
    vel: float = 0.05
    rate: float = 0.005
    tilt: float = 0.5
    action: float = 0.01
    action_rate: float = 0.05
    power: float = 0.1
    crash: float = 10.0


@struct.dataclass
class TerminationBounds:
    """True-termination bounds (distinct from time-limit truncation).

    ``cos_tilt`` is the cosine of the maximum allowed tilt of body-z from
    world-z; the default -0.5 terminates beyond 120 degrees. Termination
    exists to bound the value target, so the bounds are generous rather than
    task-shaped -- reward, not termination, expresses preference inside them.
    """

    pos: float = 5.0
    cos_tilt: float = -0.5
    rate: float = 50.0


@struct.dataclass
class InitBounds:
    """Initial-state distribution.

    Attitude is *not* uniform on SO(3): tilt termination would flag a large
    fraction of uniformly drawn attitudes dead at step zero. Instead the tilt
    is bounded by ``max_tilt`` (rotation about a uniformly random axis by an
    angle drawn uniformly below it, which bounds body-z tilt by that angle)
    and yaw is separately uniform in ``[-max_yaw, max_yaw]``.

    Rotor rates start near hover and are clipped into the alpha envelope, so
    the distribution is identical across alpha wherever the envelopes overlap.
    """

    pos_scale: float = 1.0  # m, Gaussian; clipped to 0.8 * term.pos
    vel_scale: float = 0.5  # m/s, Gaussian
    max_tilt: float = 1.0  # rad, uniform in [0, max_tilt]
    max_yaw: float = 3.141592653589793  # rad, uniform in [-max_yaw, max_yaw]
    rate_scale: float = 1.0  # rad/s, Gaussian
    rotor_scale: float = 100.0  # rad/s, Gaussian about hover, clipped to envelope


@struct.dataclass
class EnvParams:
    body: BodyParams = struct.field(default_factory=BodyParams)
    act: ActuatorParams = struct.field(default_factory=ActuatorParams)
    reward: RewardWeights = struct.field(default_factory=RewardWeights)
    term: TerminationBounds = struct.field(default_factory=TerminationBounds)
    init: InitBounds = struct.field(default_factory=InitBounds)
    dt: float = 0.01  # 100 Hz, undecimated: a reversal spans ~9 policy steps
    horizon: int = 1000  # 10 s episodes


@struct.dataclass
class EnvState:
    """Per-environment state. Unbatched; batching is `vmap` outside.

    ``t`` is the per-environment step counter -- the reference environment's
    single global clock is wrong under autoreset for any time-varying task
    (DECISIONS.md D14). ``prev_action`` feeds the action-rate penalty and the
    observation; at reset it is the hover action, so the first step carries no
    spurious action-rate cost.
    """

    x: Array  # (17,) physical state
    prev_action: Array  # (4,) last applied (clipped) action
    t: Array  # () int32 step counter
    task: Any  # task-specific state; must expose target_pos / target_vel


@dataclasses.dataclass(frozen=True)
class Task:
    """A task is data plus three pure callables; the env core never branches
    on task identity.

    ``reset(key, params) -> task_state``; ``step(task_state, params) ->
    task_state`` advances any time-varying reference by one dt; ``obs``
    returns the task-specific observation block (may be empty). ``task_state``
    must expose ``target_pos`` and ``target_vel`` -- the shared relative-error
    interface that lets hover, track and intercept use one observation
    structure.
    """

    name: str
    reset: Callable[[Array, EnvParams], Any]
    step: Callable[[Any, EnvParams], Any]
    obs: Callable[[Any, Array], Array]
    obs_dim: int


def default_env_params(
    alpha: float = 1.0, mechanism: str = "blade", **overrides
) -> EnvParams:
    """EnvParams for one point on the alpha axis, defaults elsewhere."""
    return EnvParams(act=alpha_config(alpha, mechanism), **overrides)
