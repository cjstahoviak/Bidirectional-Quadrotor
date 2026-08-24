"""JPL quaternion algebra in JAX.

Conventions (preserved exactly from the reference numpy implementation --
do not "fix" any of the sign choices below, they are internally consistent):

* **Vector-first**: ``q = [qx, qy, qz, qw]``; the scalar part is at index 3.
* **Global-to-local**: ``q2R(q)`` maps inertial vectors into the body frame,
  i.e. ``v_L = R(q) @ v_G``. Equivalently ``R(q) = (2 q_w^2 - 1) I
  - 2 q_w [q_v x] + 2 q_v q_v^T``.
* **JPL/Shuster product**: ``qmult`` uses ``-cross`` on the vector part, which
  makes the product *order preserving* for attitude matrices::

      R(qmult(p, q)) == R(p) @ R(q)

  Hamilton's convention uses ``+cross`` and reverses that composition order.
  Substituting one for the other is silent and catastrophic, so
  ``test_quaternion.py`` pins it directly.
* ``W(q) = [q_w I + [q_v x] ; -q_v^T]`` so that ``qdot = 0.5 * W(q) @ w_b``.
  Note this uses ``+skew`` while ``qmult`` uses ``-cross``. That asymmetry is
  correct for JPL and is deliberate.

All functions are batched over leading axes and safe under ``jit``/``vmap``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

__all__ = [
    "skew",
    "qmult",
    "qinv",
    "q2R",
    "R2q",
    "W",
    "rotate_vecs",
    "normalize",
    "identity",
]


def identity(shape: tuple[int, ...] = ()) -> Array:
    """Identity quaternion ``[0, 0, 0, 1]``, broadcast to ``shape + (4,)``."""
    return jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), shape + (4,))


def normalize(q: Array) -> Array:
    """Scale ``q`` to unit norm. Shape ``(..., 4) -> (..., 4)``."""
    return q / jnp.linalg.norm(q, axis=-1, keepdims=True)


def skew(v: Array) -> Array:
    """Skew-symmetric matrix of a 3-vector. ``(..., 3) -> (..., 3, 3)``."""
    zero = jnp.zeros_like(v[..., 0])
    return jnp.stack(
        [
            jnp.stack([zero, -v[..., 2], v[..., 1]], axis=-1),
            jnp.stack([v[..., 2], zero, -v[..., 0]], axis=-1),
            jnp.stack([-v[..., 1], v[..., 0], zero], axis=-1),
        ],
        axis=-2,
    )


def qmult(p: Array, q: Array) -> Array:
    """JPL quaternion product. ``(..., 4), (..., 4) -> (..., 4)``.

    Order preserving: ``R(qmult(p, q)) == R(p) @ R(q)``.
    """
    pv, ps = p[..., :3], p[..., 3:4]
    qv, qs = q[..., :3], q[..., 3:4]
    v = ps * qv + qs * pv - jnp.cross(pv, qv, axis=-1)
    s = ps * qs - jnp.sum(pv * qv, axis=-1, keepdims=True)
    return jnp.concatenate((v, s), axis=-1)


def qinv(q: Array) -> Array:
    """Quaternion conjugate (inverse for unit quaternions). ``(..., 4)``."""
    return jnp.concatenate((-q[..., :3], q[..., 3:4]), axis=-1)


def q2R(q: Array) -> Array:
    """Vector-first quaternion to global-to-local attitude matrix.

    ``(..., 4) -> (..., 3, 3)``.
    """
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    aa, bb, cc = a * a, b * b, c * c
    ab, ac, ad = a * b, a * c, a * d
    bc, bd = b * c, b * d
    cd = c * d

    return jnp.stack(
        [
            jnp.stack([1 - 2 * (cc + bb), 2 * (ab + cd), 2 * (ac - bd)], axis=-1),
            jnp.stack([2 * (ab - cd), 1 - 2 * (cc + aa), 2 * (bc + ad)], axis=-1),
            jnp.stack([2 * (ac + bd), 2 * (bc - ad), 1 - 2 * (bb + aa)], axis=-1),
        ],
        axis=-2,
    )


def R2q(R: Array) -> Array:
    """Attitude matrix to vector-first quaternion. ``(..., 3, 3) -> (..., 4)``.

    Uses Shepperd's method: form the four candidate reconstructions and select
    whichever is numerically best conditioned.

    The reference numpy version selects with ``argmax`` plus four
    ``if np.any(mask)`` branches, which is not traceable. Here all four
    candidates are computed unconditionally and selected with
    ``take_along_axis``.

    All four candidates share a *single* denominator derived from the winning
    entry ``rtm``, so there is no per-branch division by zero to guard --
    one clamp on ``rtm`` suffices. For a proper rotation matrix the four
    entries of ``rt`` sum to 4, hence ``rtm >= 1`` and the clamp never
    activates; it exists only to keep a drifted or malformed ``R`` from
    producing NaN that would poison an entire batch.
    """
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    rt = jnp.stack(
        [
            1 + r00 - r11 - r22,
            1 - r00 + r11 - r22,
            1 - r00 - r11 + r22,
            1 + r00 + r11 + r22,
        ],
        axis=-1,
    )

    mx = jnp.argmax(rt, axis=-1)
    rtm = jnp.take_along_axis(rt, mx[..., None], axis=-1)[..., 0]

    tiny = jnp.finfo(rt.dtype).tiny
    qm = 0.5 * jnp.sqrt(jnp.maximum(rtm, tiny))
    den = 4.0 * qm

    cands = jnp.stack(
        [
            jnp.stack([qm, (r01 + r10) / den, (r02 + r20) / den, (r12 - r21) / den], -1),
            jnp.stack([(r01 + r10) / den, qm, (r12 + r21) / den, (r20 - r02) / den], -1),
            jnp.stack([(r02 + r20) / den, (r12 + r21) / den, qm, (r01 - r10) / den], -1),
            jnp.stack([(r12 - r21) / den, (r20 - r02) / den, (r01 - r10) / den, qm], -1),
        ],
        axis=-2,
    )
    return jnp.take_along_axis(cands, mx[..., None, None], axis=-2)[..., 0, :]


def W(q: Array) -> Array:
    """Quaternion rate matrix: ``qdot = 0.5 * W(q) @ w_b``.

    ``(..., 4) -> (..., 4, 3)``. Equals ``[q_w I + [q_v x] ; -q_v^T]``.
    """
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack(
        [
            jnp.stack([d, -c, b], axis=-1),
            jnp.stack([c, d, -a], axis=-1),
            jnp.stack([-b, a, d], axis=-1),
            jnp.stack([-a, -b, -c], axis=-1),
        ],
        axis=-2,
    )


def rotate_vecs(q: Array, v: Array) -> Array:
    """Rotate ``v`` by ``q``: inertial -> body. ``(..., 4), (..., 3) -> (..., 3)``.

    Use ``rotate_vecs(qinv(q), v)`` for the body -> inertial direction.
    """
    return jnp.einsum("...ij,...j->...i", q2R(q), v)
