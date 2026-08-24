"""Quadrotor equations of motion as pure functions.

Two entry points:

``rigid_body_derivative`` / :func:`f13`
    The 13-state rigid body driven by an explicit wrench. ``f13`` additionally
    takes per-rotor *thrusts* and mixes them with the reference ``G1`` matrix.
    This path reproduces the reference numpy environment exactly and exists to
    validate the port (see ``tests/test_port_dynamics.py``); it has no motor
    dynamics and no gyroscopic terms.

:func:`f17`
    The full model used for the study: 17 states (rigid body plus four signed
    rotor rates), driven by a normalised action, with rotor lag, alpha-dependent
    thrust/torque coefficients and gyroscopic coupling.

State layout (flat, batched over leading axes)::

    x13 = [ p(3) | v(3) | q(4) | w_b(3) ]
    x17 = [ p(3) | v(3) | q(4) | w_b(3) | w_r(4) ]

``p``/``v`` are inertial, ``q`` is JPL vector-first global-to-local, ``w_b`` is
the body angular velocity and ``w_r`` are signed rotor rates.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from . import actuators, quaternion as quat
from .aero import drag_force_inertial
from .params import ActuatorParams, BodyParams

__all__ = [
    "N_STATE_RIGID",
    "N_STATE",
    "N_ACTION",
    "P", "V", "Q", "WB", "WR",
    "mixing_matrix",
    "wrench_from_thrusts",
    "wrench_from_omega",
    "rigid_body_derivative",
    "f13",
    "f17",
]

N_STATE_RIGID = 13
N_STATE = 17
N_ACTION = 4

P = slice(0, 3)
V = slice(3, 6)
Q = slice(6, 10)
WB = slice(10, 13)
WR = slice(13, 17)

_ZB = jnp.array([0.0, 0.0, 1.0])


def mixing_matrix(body: BodyParams, act: ActuatorParams) -> Array:
    """Reference ``G1``: per-rotor thrust -> ``[f_z, tau_x, tau_y, tau_z]``.

    Only valid while the torque-to-thrust ratio is constant, i.e. for forward
    rotation or a fully symmetric rotor. The study's general path is
    :func:`wrench_from_omega`.
    """
    lsinb = body.arm_length * jnp.sin(body.beta)
    lcosb = body.arm_length * jnp.cos(body.beta)
    cqt = act.cq_fwd / act.ct_fwd
    return jnp.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [lsinb, -lsinb, -lsinb, lsinb],
            [-lcosb, -lcosb, lcosb, lcosb],
            [cqt, -cqt, cqt, -cqt],
        ]
    )


def wrench_from_thrusts(
    thrusts: Array, body: BodyParams, act: ActuatorParams
) -> tuple[Array, Array]:
    """``(f_z, M)`` from per-rotor thrusts via ``G1``. ``(..., 4) -> (...), (..., 3)``."""
    ftau = jnp.einsum("ij,...j->...i", mixing_matrix(body, act), thrusts)
    return ftau[..., 0], ftau[..., 1:4]


def wrench_from_omega(
    omega: Array, omega_dot: Array, body: BodyParams, act: ActuatorParams
) -> tuple[Array, Array]:
    """``(f_z, M)`` from signed rotor rates, including gyroscopic terms.

    Yaw torque is summed from per-rotor drag torques rather than scaled off
    thrust, so that reverse yaw authority (``alpha_Q``) degrades independently
    of reverse thrust authority (``alpha``).

    Two rotor-inertia effects are included, both active only when ``Ip > 0``.
    Both are sign sensitive and therefore specific to bidirectional operation:
    reversing a rotor flips ``s_i * w_i``, swinging the net rotor angular
    momentum and coupling it into attitude.

    * precession   ``-w_b x h_r``      with ``h_r = Ip * sum(s_i w_i) z_b``
    * spin-up reaction ``-Ip * sum(s_i wdot_i)`` about body z
    """
    thrusts = actuators.thrust_from_omega(omega, act)
    torques = actuators.torque_from_omega(omega, act)

    lsinb = body.arm_length * jnp.sin(body.beta)
    lcosb = body.arm_length * jnp.cos(body.beta)
    t0, t1, t2, t3 = (thrusts[..., i] for i in range(4))

    f_z = thrusts.sum(axis=-1)
    tau_x = lsinb * (t0 - t1 - t2 + t3)
    tau_y = -lcosb * (t0 + t1 - t2 - t3)
    tau_z = (act.spin_dirs * torques).sum(axis=-1)

    M = jnp.stack([tau_x, tau_y, tau_z], axis=-1)

    # Rotor angular momentum along body z, and its rate.
    h_z = act.Ip * (act.spin_dirs * omega).sum(axis=-1)
    hdot_z = act.Ip * (act.spin_dirs * omega_dot).sum(axis=-1)
    h_r = h_z[..., None] * _ZB
    reaction = -hdot_z[..., None] * _ZB
    return f_z, M, h_r, reaction


def rigid_body_derivative(
    x: Array,
    f_z: Array,
    M: Array,
    body: BodyParams,
    h_rotor: Array | None = None,
) -> Array:
    """13-state derivative from a body-frame wrench. ``(..., 13) -> (..., 13)``.

    ``h_rotor`` is the rotor angular momentum in the body frame; when supplied
    it enters the Euler equation as ``-w_b x (J w_b + h_r)``.
    """
    v = x[..., V]
    q = x[..., Q]
    wb = x[..., WB]

    zbi = quat.rotate_vecs(quat.qinv(q), _ZB)  # body z-axis, inertial frame
    fa = drag_force_inertial(v, q, body)

    p_dot = v
    v_dot = (f_z[..., None] * zbi + fa) / body.mass + body.gravity * _ZB
    q_dot = 0.5 * jnp.einsum("...ij,...j->...i", quat.W(q), wb)

    Jw = wb * body.inertia_diag
    if h_rotor is not None:
        Jw = Jw + h_rotor
    w_dot = (-jnp.cross(wb, Jw, axis=-1) + M) / body.inertia_diag

    return jnp.concatenate([p_dot, v_dot, q_dot, w_dot], axis=-1)


def f13(
    x: Array, thrusts: Array, body: BodyParams, act: ActuatorParams
) -> Array:
    """Reference-equivalent 13-state derivative driven by per-rotor thrusts.

    Validation path only -- no motor lag, no gyroscopic terms. Matches the
    numpy environment's ``dynamics()`` exactly.
    """
    f_z, M = wrench_from_thrusts(thrusts, body, act)
    return rigid_body_derivative(x, f_z, M, body)


def f17(
    x: Array, action: Array, body: BodyParams, act: ActuatorParams
) -> Array:
    """Full 17-state derivative driven by a normalised action in ``[-1, 1]^4``."""
    omega = x[..., WR]
    omega_cmd = actuators.omega_cmd_from_action(action, act)
    w_dot_rotor = actuators.omega_dot(omega, omega_cmd, act)

    f_z, M, h_r, reaction = wrench_from_omega(omega, w_dot_rotor, body, act)
    rigid = rigid_body_derivative(x[..., :N_STATE_RIGID], f_z, M + reaction, body, h_r)
    return jnp.concatenate([rigid, w_dot_rotor], axis=-1)
