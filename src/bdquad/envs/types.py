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
    """Weights for the controller-free reward (DESIGN.md section 5, D9/D24).

    The tracking terms are **bounded positive kernels**, not quadratic
    penalties. The first quadratic-penalty-plus-alive-bonus formulation had a
    measured failure mode: expected per-step reward was negative over most of
    the initial-state distribution, which made early termination the
    return-maximising policy -- the trained agent crashed *sooner* than the
    untrained one. Positive kernels remove the incentive by construction:
    surviving anywhere earns more than dying, and reward still peaks at the
    target (the fine position kernel is locally quadratic there, so the
    LQR-like interpretation survives where it matters).

    The action and power costs are fairness controls for the alpha comparison
    (DECISIONS.md D10) and must not be zeroed to "help training" without
    recording a decision. Kernel widths are part of the task definition and
    are identical across alpha.
    """

    pos: float = 1.0
    pos_sigma: float = 0.8  # m; fine kernel, locally quadratic at the target
    pos_sigma_coarse: float = 4.0  # m; keeps gradient alive across the init ball
    vel: float = 0.25
    vel_sigma: float = 2.0  # m/s
    upright: float = 0.25
    rate: float = 5e-4
    action: float = 0.01
    action_rate: float = 0.02
    power: float = 0.05
    crash: float = 10.0

    @property
    def max_step_reward(self) -> float:
        """Upper bound on the per-step reward (all kernels at their peak)."""
        return self.pos + self.vel + self.upright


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
