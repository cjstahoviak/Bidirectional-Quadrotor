"""Fixed-step integrators with quaternion renormalisation.

RK4 is the default. The reference numpy environment uses forward Euler, which
is energy-growing on oscillatory modes; RL policies reliably discover and
exploit that kind of integrator artifact, and on GPU the extra derivative
evaluations are effectively free. :func:`euler` is retained because reproducing
the reference trajectories bit-for-bit requires matching its integrator.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
from jax import Array

from .rigidbody import Q

__all__ = ["euler", "rk4", "renormalize_quaternion"]

Derivative = Callable[[Array], Array]


def renormalize_quaternion(x: Array) -> Array:
    """Rescale the quaternion block to unit norm, absorbing integration drift."""
    q = x[..., Q]
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    return jnp.concatenate([x[..., : Q.start], q, x[..., Q.stop :]], axis=-1)


def euler(f: Derivative, x: Array, dt: float) -> Array:
    """Forward Euler step. Matches the reference environment."""
    return renormalize_quaternion(x + f(x) * dt)


def rk4(f: Derivative, x: Array, dt: float) -> Array:
    """Classical fourth-order Runge-Kutta step."""
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return renormalize_quaternion(x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))
