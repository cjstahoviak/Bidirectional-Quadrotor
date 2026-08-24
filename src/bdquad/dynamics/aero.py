"""Aerodynamic drag, ported from the reference numpy environment.

Anisotropic body-frame linear drag plus a quadratic vertical (induced) term
that grows with horizontal airspeed.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from . import quaternion as quat
from .params import BodyParams

__all__ = ["drag_force_inertial"]


def drag_force_inertial(v: Array, q: Array, body: BodyParams) -> Array:
    """Drag force in the inertial frame. ``(..., 3), (..., 4) -> (..., 3)``."""
    vrb = quat.rotate_vecs(q, v - body.wind)  # relative wind, body frame
    kd = body.drag_coeffs
    fab = jnp.stack(
        [
            -kd[0] * vrb[..., 0],
            -kd[1] * vrb[..., 1],
            -kd[2] * vrb[..., 2] + body.kh * (vrb[..., 0] ** 2 + vrb[..., 1] ** 2),
        ],
        axis=-1,
    )
    return quat.rotate_vecs(quat.qinv(q), fab)
