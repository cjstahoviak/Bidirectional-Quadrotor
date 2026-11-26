"""Physical and actuator parameters.

Both structs are ``flax.struct`` pytrees, so numeric fields may be traced
arrays. That is what lets ``alpha`` be swept with ``vmap`` rather than looped
over in Python. Fields that select code paths (``mechanism``) are marked
``pytree_node=False`` so they stay static under ``jit``.

Defaults reproduce the reference numpy environment (Sun et al. 2022 quadrotor).
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
from flax import struct
from jax import Array

# Rotor spin directions about body +z, matching the yaw row of the reference
# mixing matrix G1 = [..., [cq/ct, -cq/ct, cq/ct, -cq/ct]].
SPIN_DIRS = (1.0, -1.0, 1.0, -1.0)

Mechanism = Literal["blade", "rate"]


@struct.dataclass
class BodyParams:
    """Rigid body, geometry and aerodynamics."""

    mass: float = 1.0
    inertia_diag: Array = struct.field(
        default_factory=lambda: jnp.array([0.005, 0.005, 0.009])
    )
    gravity: float = -9.81  # signed, z-up
    arm_length: float = 0.14
    beta: float = 0.9773843811168246  # deg2rad(56), rotor placement angle
    drag_coeffs: Array = struct.field(
        default_factory=lambda: jnp.array([0.26, 0.28, 0.42])
    )
    kh: float = 0.01  # quadratic vertical (induced) drag
    wind: Array = struct.field(default_factory=lambda: jnp.zeros(3))

    @property
    def J(self) -> Array:
        return jnp.diag(self.inertia_diag)

    @property
    def Jinv(self) -> Array:
        return jnp.diag(1.0 / self.inertia_diag)

    @property
    def hover_thrust_total(self) -> Array:
        return self.mass * jnp.abs(self.gravity)


@struct.dataclass
class ActuatorParams:
    """Rotor actuation, including the reverse-thrust fraction ``alpha``.

    ``alpha`` is the study's independent variable: the fraction of forward
    thrust available in reverse.

    * ``alpha = 0``   unidirectional,        envelope ``[0, +T_max]``
    * ``0 < alpha < 1`` partially bidirectional, ``[-alpha*T_max, +T_max]``
    * ``alpha = 1``   fully bidirectional,   ``[-T_max, +T_max]``

    It is realised by one of two mechanisms, deliberately matched so their
    *static* envelopes are identical and only the transient differs (see
    ``actuators.py``). ``alpha`` may be a scalar or a ``(4,)`` array; the paper
    sweeps a uniform scalar but per-rotor asymmetry costs nothing to support.
    """

    alpha: Array = struct.field(default_factory=lambda: jnp.asarray(1.0))
    alpha_Q: Array = struct.field(default_factory=lambda: jnp.asarray(1.0))
    mechanism: Mechanism = struct.field(pytree_node=False, default="blade")

    omega_max: float = 2549.0  # rad/s; thrust-to-weight ~4 at the defaults
    #: Rotor rate that every actuation cost and the observation's rotor block
    #: are measured against, when it must differ from ``omega_max``. ``None``
    #: (the default) means ``omega_max``. Matched authority (E7) changes the
    #: ceiling itself with alpha, and sets this to the default ceiling so the
    #: costs and the policy input are not rescaled by the factor under study
    #: (D40).
    omega_ref: float | None = None
    ct_fwd: float = 1.51e-6
    cq_fwd: float = 2.37e-8
    tau_motor: float = 0.03  # first-order rotor lag [s]
    Ip: float = 0.0  # rotor polar inertia; enables gyroscopic terms

    spin_dirs: Array = struct.field(
        default_factory=lambda: jnp.asarray(SPIN_DIRS)
    )

    @property
    def thrust_max(self) -> float:
        """Peak *forward* thrust of a single rotor [N]."""
        return self.ct_fwd * self.omega_max**2

    @property
    def omega_norm(self):
        """Rotor rate that costs and observations are normalised by."""
        return self.omega_max if self.omega_ref is None else self.omega_ref

    @property
    def command_scale(self):
        """Converts an action, which is a rotor-rate command in units of this
        configuration's ceiling, into units of the reference rate, so that
        action costs price the same physical command the same at every
        alpha. Exactly 1 unless ``omega_ref`` is set (D40)."""
        return 1.0 if self.omega_ref is None else self.omega_max / self.omega_ref


def omega_for_thrust(thrust: Array, act: ActuatorParams) -> Array:
    """Forward rotor rate producing ``thrust`` [N]. Inverse of ``T = ct w|w|``."""
    return jnp.sqrt(jnp.asarray(thrust) / act.ct_fwd)


def hover_omega(body: BodyParams, act: ActuatorParams) -> Array:
    """Per-rotor rate holding a hover, assuming an even four-way split."""
    return omega_for_thrust(body.hover_thrust_total / 4.0, act)


def alpha_config(
    alpha: float,
    mechanism: Mechanism = "blade",
    alpha_Q: float | None = None,
    **kwargs,
) -> ActuatorParams:
    """Build an :class:`ActuatorParams` for one point on the alpha axis.

    ``alpha_Q`` defaults to ``alpha`` (reverse yaw authority degrading in step
    with reverse thrust authority) pending propeller data.
    """
    return ActuatorParams(
        alpha=jnp.asarray(float(alpha)),
        alpha_Q=jnp.asarray(float(alpha if alpha_Q is None else alpha_Q)),
        mechanism=mechanism,
        **kwargs,
    )


UNIDIRECTIONAL = 0.0
FULLY_BIDIRECTIONAL = 1.0
#: The six alpha levels every experiment sweeps (docs/DESIGN.md section 9).
ALPHA_SWEEP = (0.0, 0.15, 0.3, 0.5, 0.75, 1.0)
