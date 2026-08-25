"""Constrained control allocation: desired wrench -> per-rotor thrusts in the
alpha envelope.

The geometric controller emits a wrench ``[T_d, tau_x, tau_y, tau_z]`` and the
reference implementation realises it through ``inv(G1)``, which assumes
unbounded signed thrust -- physically valid only at ``alpha = 1``
(DECISIONS.md D16). This module produces the fair classical baseline at every
alpha by allocating within the per-rotor box ``[-alpha*T_max, +T_max]``
(mechanism-independent by the matched-envelope construction).

**Priority order** (the standard quadrotor cascade): roll/pitch torque first,
then yaw torque, then collective thrust. Attitude is what keeps the vehicle
recoverable; yaw and altitude errors are survivable.

Structure of the solution. ``inv(G1)`` maps unit wrench components to thrust
patterns ``u_T, u_x, u_y, u_z`` (each ``(4,)``), so the allocation is::

    u(T', g_xy, g_z) = T' * u_T + g_xy * (tau_x u_x + tau_y u_y)
                              + g_z  * tau_z u_z

with scalings ``g_xy, g_z in [0, 1]`` and a re-chosen collective ``T'``.
Because ``u_T = [1,1,1,1]/4``, collective shifts all rotors equally: for fixed
torque components ``c_i`` the feasible collective interval is::

    T' in [ 4 * max_i(lo_i - c_i),  4 * min_i(hi_i - c_i) ]

The cascade keeps ``g_xy = 1`` whenever *some* collective makes roll/pitch
feasible (sacrificing yaw and altitude tracking first), else scales roll/pitch
down; then maximises ``g_z``; then clips ``T_d`` into the final interval. Note
this can *raise* collective above the request to buy torque headroom -- the
correct behaviour for a low-alpha vehicle, where large differential thrust is
only available around a higher operating point.

Each maximal scaling is found by bisection: the infeasibility gap
``phi(g) = interval_lo(g) - interval_hi(g)`` is a max of affine functions of
``g`` minus a min of affine functions, hence convex, and ``phi(0) <= 0``
(the box contains 0), so its nonpositive sublevel set on ``[0, 1]`` is an
interval anchored at 0 and bisection on the right edge is exact. A fixed 40
iterations resolves ``g`` to ~1e-12 and keeps the whole thing jittable.

**Axis preservation under saturation.** When roll/pitch demand is infeasible
the cascade scales the *whole* ``(tau_x, tau_y)`` vector by one factor, so the
achieved torque stays parallel to the commanded one: the vehicle rotates about
the intended axis, just more slowly. A weighted least-squares allocator does
not have this property -- it redistributes error between the two axes to
minimise the residual norm, tilting the rotation axis. This is a deliberate
control choice, not an approximation error, and the tests assert it directly.

The optimality reference is SciPy's box-constrained least squares with
lexicographic weights, in ``tests/test_allocation.py`` -- kept out of the
package so the runtime path stays pure JAX. Agreement with it is asserted in
the regime where the two objectives coincide (attitude fully feasible);
outside it the cascade's own contract (axis preservation + maximal scaling)
is what is pinned.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..dynamics.actuators import thrust_limits
from ..dynamics.params import ActuatorParams, BodyParams
from ..dynamics.rigidbody import mixing_matrix

__all__ = ["allocate", "wrench_of"]

_BISECT_ITERS = 40


def wrench_of(thrusts: Array, body: BodyParams, act: ActuatorParams) -> Array:
    """Achieved wrench ``[T, tau_x, tau_y, tau_z]`` of a thrust vector."""
    return jnp.einsum(
        "ij,...j->...i", mixing_matrix(body, act), thrusts
    )


def _collective_interval(c: Array, lo: Array, hi: Array) -> tuple[Array, Array]:
    """Feasible collective range given per-rotor torque components ``c``."""
    return 4.0 * jnp.max(lo - c, axis=-1), 4.0 * jnp.min(hi - c, axis=-1)


def _max_feasible_scale(base: Array, scaled: Array, lo: Array, hi: Array) -> Array:
    """Largest ``g in [0, 1]`` with ``base + g * scaled`` collective-feasible.

    Assumes feasibility at ``g = 0``; see module docstring for why bisection
    on the convex infeasibility gap is exact.
    """

    def gap(g):
        t_lo, t_hi = _collective_interval(base + g[..., None] * scaled, lo, hi)
        return t_lo - t_hi

    feasible_at_1 = gap(jnp.ones(base.shape[:-1])) <= 0.0
    g_lo = jnp.zeros(base.shape[:-1])
    g_hi = jnp.ones(base.shape[:-1])
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (g_lo + g_hi)
        ok = gap(mid) <= 0.0
        g_lo = jnp.where(ok, mid, g_lo)
        g_hi = jnp.where(ok, g_hi, mid)
    return jnp.where(feasible_at_1, 1.0, g_lo)


def allocate(
    wrench: Array, body: BodyParams, act: ActuatorParams
) -> Array:
    """Per-rotor thrusts realising ``wrench`` as nearly as priority allows.

    ``wrench``: ``(..., 4)`` as ``[T_d, tau_x, tau_y, tau_z]``.
    Returns thrusts ``(..., 4)`` guaranteed inside the alpha envelope.

    When the unconstrained solution ``inv(G1) @ wrench`` already lies in the
    box it is returned exactly (the cascade is the identity there), so at
    ``alpha = 1`` under mild commands this reproduces the reference
    controller bit-for-bit.
    """
    lo, hi = thrust_limits(act)
    G1inv = jnp.linalg.inv(mixing_matrix(body, act))

    T_d = wrench[..., 0]
    u_att = jnp.einsum(
        "ij,...j->...i", G1inv[:, 1:3], wrench[..., 1:3]
    )
    u_yaw = G1inv[:, 3] * wrench[..., 3:4]

    # Cascade: full attitude if any collective admits it; else scale attitude
    # (with yaw already surrendered). Both branches are computed and selected.
    att_lo, att_hi = _collective_interval(u_att, lo, hi)
    att_ok = att_lo <= att_hi

    g_xy_scaled = _max_feasible_scale(jnp.zeros_like(u_att), u_att, lo, hi)
    g_xy = jnp.where(att_ok, 1.0, g_xy_scaled)
    c_att = g_xy[..., None] * u_att

    g_z = jnp.where(
        att_ok, _max_feasible_scale(c_att, u_yaw, lo, hi), 0.0
    )
    c = c_att + g_z[..., None] * u_yaw

    t_lo, t_hi = _collective_interval(c, lo, hi)
    T = jnp.clip(T_d, t_lo, t_hi)

    u = T[..., None] / 4.0 + c
    # exact by construction; the clip only absorbs bisection round-off
    return jnp.clip(u, lo, hi)
