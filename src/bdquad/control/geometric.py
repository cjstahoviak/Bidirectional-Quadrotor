"""Geometric position + attitude controller (Lee et al. / Sun et al. 2022).

A faithful JAX port of the reference numpy environment's ``des()`` /
``state_error()`` / ``control()``, generalised from static hover to an
arbitrary reference. It serves two purposes:

1. It drives the Phase 0 port-validation trajectories.
2. It is the classical baseline row of the study.

**This controller is inherently, unboundedly bidirectional.** It allocates
through ``inv(G1)``, which emits whatever signed per-rotor thrust the desired
wrench requires, with no actuator envelope. It is therefore only physically
realisable at ``alpha = 1``. Producing a fair classical baseline at
``alpha < 1`` needs the constrained allocator planned for Phase 4; until that
exists, do not report this controller's numbers at reduced alpha.

For the same reason its notion of "desired attitude" must not be used to shape
the RL reward -- doing so would score a low-alpha vehicle against a fully
bidirectional expert's intent. See ``docs/DECISIONS.md``.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct
from jax import Array

from ..dynamics import quaternion as quat
from ..dynamics.aero import drag_force_inertial
from ..dynamics.params import ActuatorParams, BodyParams
from ..dynamics.rigidbody import P, Q, V, WB, mixing_matrix

__all__ = ["ControllerGains", "Reference", "desired_attitude", "state_error", "wrench", "control"]

_ZB = jnp.array([0.0, 0.0, 1.0])
_EPS = float(jnp.finfo(jnp.float64).eps)


@struct.dataclass
class ControllerGains:
    """Reference gains. Note ``kp``/``kv`` shape the *desired attitude*."""

    kr: float = 200.0  # attitude
    kw: float = 15.0  # body rate
    kp: float = 5.0  # position
    kv: float = 5.0  # velocity


@struct.dataclass
class Reference:
    """Trajectory reference. Defaults reproduce a static hover at the origin."""

    pos: Array = struct.field(default_factory=lambda: jnp.zeros(3))
    vel: Array = struct.field(default_factory=lambda: jnp.zeros(3))
    acc: Array = struct.field(default_factory=lambda: jnp.zeros(3))
    yaw: Array = struct.field(default_factory=lambda: jnp.asarray(0.0))
    omega: Array = struct.field(default_factory=lambda: jnp.zeros(3))
    alpha_ang: Array = struct.field(default_factory=lambda: jnp.zeros(3))


def _safe_normalize(
    u: Array, fallback: Array, tol: float
) -> Array:
    """Normalise ``u``, substituting ``fallback`` where it is degenerate.

    The denominator is clamped *before* the divide so the unselected branch
    never evaluates to NaN -- a plain ``where`` around a ``0/0`` still returns
    NaN gradients, and a single NaN would poison an entire batched rollout.
    Where ``|u| >= tol`` the result is bit-identical to ``u / |u|``, which is
    what keeps this guard invisible to the port-validation gate.
    """
    n = jnp.linalg.norm(u, axis=-1, keepdims=True)
    safe_n = jnp.where(n < tol, 1.0, n)
    return jnp.where(n < tol, fallback, u / safe_n)


def desired_attitude(
    x: Array, body: BodyParams, gains: ControllerGains, ref: Reference
) -> tuple[Array, Array]:
    """Desired attitude quaternion and total thrust. ``(..., 13) -> (..., 4), (...)``.

    Builds the desired thrust direction from a PD law on position and velocity,
    then completes a rotation whose body-z aligns with it and whose body-x lies
    in the commanded yaw direction.
    """
    p, v, q = x[..., P], x[..., V], x[..., Q]

    ex = ref.pos - p
    ev = ref.vel - v
    vec = gains.kp * ex + gains.kv * ev + ref.acc

    fa = drag_force_inertial(v, q, body)
    gvec = body.gravity * _ZB
    Tdzbd = (vec - gvec) * body.mass - fa

    # Desired body-z. Degenerate only if the commanded force vanishes entirely.
    zbd = _safe_normalize(Tdzbd, _ZB, 2 * _EPS)
    Td = jnp.sum(Tdzbd * zbd, axis=-1)

    cy, sy = jnp.cos(ref.yaw), jnp.sin(ref.yaw)
    b1c = jnp.stack([cy, sy, jnp.zeros_like(cy)], axis=-1)
    b1c = jnp.broadcast_to(b1c, zbd.shape)
    # Perpendicular to b1c in the horizontal plane; used as the fallback basis
    # when b3d is parallel to b1c, in which case it is exactly orthogonal to
    # b3d and the fallback cross product is well conditioned.
    b1perp = jnp.broadcast_to(
        jnp.stack([-sy, cy, jnp.zeros_like(cy)], axis=-1), zbd.shape
    )

    b3d = zbd
    fallback = jnp.cross(b3d, b1perp, axis=-1)
    b2d = _safe_normalize(jnp.cross(b3d, b1c, axis=-1), fallback, 1e-12)
    b1d = jnp.cross(b2d, b3d, axis=-1)

    # Rows are the body axes expressed in inertial, i.e. global-to-local.
    Rd = jnp.stack([b1d, b2d, b3d], axis=-2)
    qd = quat.R2q(Rd)

    # q and -q are the same rotation; keep qd in q's hemisphere so the error
    # quaternion's vector part stays small.
    flip = jnp.sum(q * qd, axis=-1, keepdims=True) < 0
    qd = jnp.where(flip, -qd, qd)
    return qd, Td


def state_error(
    x: Array, body: BodyParams, gains: ControllerGains, ref: Reference
) -> tuple[Array, Array, Array]:
    """``(eq, ew, Td)``: attitude error quaternion, rate error, total thrust."""
    q, wb = x[..., Q], x[..., WB]
    qd, Td = desired_attitude(x, body, gains, ref)

    eq = quat.qmult(qd, quat.qinv(q))  # rotation from body to desired body

    # Feedforward angular velocity, expressed relative to the current body frame.
    qbd = quat.qmult(q, quat.qinv(qd))
    wbd = quat.rotate_vecs(qbd, jnp.broadcast_to(ref.omega, wb.shape))
    return eq, wbd - wb, Td


def wrench(
    x: Array,
    body: BodyParams,
    gains: ControllerGains | None = None,
    ref: Reference | None = None,
) -> Array:
    """Desired wrench ``[T_d, tau_x, tau_y, tau_z]``. ``(..., 13) -> (..., 4)``.

    The controller's output before any allocation -- what it *wants*, with no
    actuator envelope applied. ``control`` realises it through ``inv(G1)``
    (alpha = 1 only); ``baseline.classical_action`` realises it through the
    constrained allocator at any alpha.
    """
    gains = ControllerGains() if gains is None else gains
    ref = Reference() if ref is None else ref

    wb = x[..., WB]
    eq, ew, Td = state_error(x, body, gains, ref)

    ad = jnp.broadcast_to(ref.alpha_ang, wb.shape)
    ar = gains.kr * eq[..., 0:3] + gains.kw * ew + ad

    Jw = wb * body.inertia_diag
    tau = ar * body.inertia_diag + jnp.cross(wb, Jw, axis=-1)
    return jnp.concatenate([Td[..., None], tau], axis=-1)


def control(
    x: Array,
    body: BodyParams,
    act: ActuatorParams,
    gains: ControllerGains | None = None,
    ref: Reference | None = None,
) -> Array:
    """Per-rotor thrust commands [N]. ``(..., 13) -> (..., 4)``.

    Commands are **unbounded and signed** -- see the module docstring.
    """
    w = wrench(x, body, gains, ref)
    G1inv = jnp.linalg.inv(mixing_matrix(body, act))
    return jnp.einsum("ij,...j->...i", G1inv, w)
