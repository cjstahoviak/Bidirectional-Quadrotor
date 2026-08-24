"""Quaternion algebra: convention pinning and agreement with the reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.dynamics import quaternion as Q

from .reference import quaternions_numpy as qnp

N = 64


@pytest.fixture
def q():
    k = jax.random.PRNGKey(0)
    return Q.normalize(jax.random.normal(k, (N, 4), dtype=jnp.float64))


@pytest.fixture
def p():
    k = jax.random.PRNGKey(1)
    return Q.normalize(jax.random.normal(k, (N, 4), dtype=jnp.float64))


def test_q2R_is_a_rotation(q):
    R = Q.q2R(q)
    eye = jnp.einsum("...ij,...kj->...ik", R, R)
    assert jnp.abs(eye - jnp.eye(3)).max() < 1e-13
    assert jnp.abs(jnp.linalg.det(R) - 1.0).max() < 1e-13


def test_q2R_matches_reference(q):
    assert np.abs(np.asarray(Q.q2R(q)) - qnp.q2R(np.asarray(q))).max() < 1e-14


def test_R2q_matches_reference(q):
    R = np.asarray(Q.q2R(q))
    got, want = np.asarray(Q.R2q(jnp.asarray(R))), qnp.R2q(R)
    assert np.abs(got - want).max() < 1e-13


def test_R2q_inverts_q2R(q):
    # q and -q are the same rotation, so compare up to sign.
    back = Q.R2q(Q.q2R(q))
    sign = jnp.sign(jnp.sum(back * q, axis=-1, keepdims=True))
    assert jnp.abs(back * sign - q).max() < 1e-13


def test_R2q_is_jittable(q):
    """The reference uses data-dependent branching; the port must not."""
    R = Q.q2R(q)
    assert jnp.abs(jax.jit(Q.R2q)(R) - Q.R2q(R)).max() == 0.0


def test_R2q_all_four_shepperd_branches_are_exercised():
    """Cover each pivot of the branch selection, not just the common one."""
    # 180-degree rotations about x, y, z drive the pivot to 0, 1, 2; identity to 3.
    quats = jnp.array(
        [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    )
    R = Q.q2R(quats)
    rt = jnp.stack(
        [
            1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2],
            1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2],
            1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2],
            1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2],
        ],
        axis=-1,
    )
    assert set(np.asarray(jnp.argmax(rt, axis=-1)).tolist()) == {0, 1, 2, 3}
    back = Q.R2q(R)
    sign = jnp.sign(jnp.sum(back * quats, axis=-1, keepdims=True))
    assert jnp.abs(back * sign - quats).max() < 1e-13


def test_qmult_matches_reference(p, q):
    got = np.asarray(Q.qmult(p, q))
    want = qnp.qmult(np.asarray(p), np.asarray(q))
    assert np.abs(got - want).max() < 1e-14


def test_qmult_is_order_preserving(p, q):
    """Pins the JPL/Shuster convention.

    Hamilton's ``+cross`` would reverse this composition, silently and
    catastrophically. This is the single highest-risk property in the port.
    """
    lhs = Q.q2R(Q.qmult(p, q))
    rhs = jnp.einsum("...ij,...jk->...ik", Q.q2R(p), Q.q2R(q))
    assert jnp.abs(lhs - rhs).max() < 1e-13


def test_qinv_is_a_left_and_right_inverse(q):
    ident = jnp.array([0.0, 0.0, 0.0, 1.0])
    for prod in (Q.qmult(q, Q.qinv(q)), Q.qmult(Q.qinv(q), q)):
        assert jnp.abs(jnp.abs(prod) - jnp.abs(ident)).max() < 1e-13


def test_rotate_vecs_matches_reference(q):
    v = np.asarray(jax.random.normal(jax.random.PRNGKey(2), (N, 3), dtype=jnp.float64))
    got = np.asarray(Q.rotate_vecs(q, jnp.asarray(v)))
    assert np.abs(got - qnp.rotate_vecs(np.asarray(q), v)).max() < 1e-13


def test_rotate_vecs_round_trip_is_identity(q):
    v = jax.random.normal(jax.random.PRNGKey(3), (N, 3), dtype=jnp.float64)
    assert jnp.abs(Q.rotate_vecs(Q.qinv(q), Q.rotate_vecs(q, v)) - v).max() < 1e-13


def test_W_matches_reference(q):
    assert np.abs(np.asarray(Q.W(q)) - qnp.W(np.asarray(q))).max() < 1e-14


def test_W_generates_the_correct_rotation_rate(q):
    """qdot = 0.5 W(q) w must agree with finite-differencing the attitude.

    Checks W's sign convention against q2R independently of the reference.
    """
    w = jax.random.normal(jax.random.PRNGKey(4), (N, 3), dtype=jnp.float64) * 0.1
    h = 1e-7
    qdot = 0.5 * jnp.einsum("...ij,...j->...i", Q.W(q), w)
    q_next = Q.normalize(q + h * qdot)
    # Body-frame rate: R(q_next) ~ (I - h[w x]) R(q)
    R, Rn = Q.q2R(q), Q.q2R(q_next)
    predicted = jnp.einsum("...ij,...jk->...ik", jnp.eye(3) - h * Q.skew(w), R)
    assert jnp.abs(Rn - predicted).max() < 1e-9


def test_skew_matches_reference():
    v = np.asarray(jax.random.normal(jax.random.PRNGKey(5), (N, 3), dtype=jnp.float64))
    assert np.abs(np.asarray(Q.skew(jnp.asarray(v))) - qnp.skew(v)).max() < 1e-15


def test_skew_is_the_cross_product_operator():
    k1, k2 = jax.random.split(jax.random.PRNGKey(6))
    a = jax.random.normal(k1, (N, 3), dtype=jnp.float64)
    b = jax.random.normal(k2, (N, 3), dtype=jnp.float64)
    got = jnp.einsum("...ij,...j->...i", Q.skew(a), b)
    assert jnp.abs(got - jnp.cross(a, b, axis=-1)).max() < 1e-13
