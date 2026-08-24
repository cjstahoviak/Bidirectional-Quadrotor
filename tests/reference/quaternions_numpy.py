"""
Library for quaternion operations. These quaternions follow JPL convention,
i.e., vector-first, global-to-local:

vL = q * vG * q^
"""


import numpy as np
import numpy.typing as npt
from numpy.linalg import norm
from numpy.random import rand


def skew(v: np.ndarray):
    """
    Calculates the skew symmetric matrix of a 3-vector

    Parameters:
    v: ndarray
        (..., 3) vector

    Returns:
    skew: ndarray
        (..., 3, 3) skew symmetric matrix of vector
    """
    out = np.empty(v.shape[:-1] + (3, 3))
    out[..., 0, 0] = 0
    out[..., 0, 1] = -v[..., 2]
    out[..., 0, 2] = v[..., 1]
    out[..., 1, 0] = v[..., 2]
    out[..., 1, 1] = 0
    out[..., 1, 2] = -v[..., 0]
    out[..., 2, 0] = -v[..., 1]
    out[..., 2, 1] = v[..., 0]
    out[..., 2, 2] = 0
    return out


def qmult(p, q):
    """
    Calculates the quaternion product of two quaternions

    Parameters:
    -----------
    p: ndarray
        (..., 4) Vector-first quaternion
    q: ndarray
        (..., 4) Vector-first quaternion

    Returns:
    qmult: ndarray
        (..., 4) quaternion product of p and q
    """

    v = p[..., 3, None] * q[..., :3] + q[..., 3, None] * p[..., :3] - np.cross(p[..., :3], q[..., :3], axis=-1)
    s = p[..., 3, None] * q[..., 3, None] - np.sum(p[..., :3] * q[..., :3], axis=-1)[..., None]

    return np.concatenate((v, s), axis=-1)


def qinv(q):
    """
    Calculates the inverse of a quaternion

    Parameters:
    -----------
    q: ndarray
        (..., 4) Vector-first quaternion

    Returns:
    qi: ndarray
        (..., 4) Inverse of quaternion
    """
    out = np.copy(q)
    out[..., :3] *= -1
    return out


def q2R(q):
    """
    Converts vector-first attitude quaternion to attitude matrix

    Paramaters
    ----------
    q : ndarray
        (4,) vector-first attitude quaternion

    Returns
    -------
    R : ndarray
        (3,3) attitude matrix
    """

    aa = q[..., 0] ** 2
    ab = q[..., 0] * q[..., 1]
    ac = q[..., 0] * q[..., 2]
    ad = q[..., 0] * q[..., 3]
    bb = q[..., 1] ** 2
    bc = q[..., 1] * q[..., 2]
    bd = q[..., 1] * q[..., 3]
    cc = q[..., 2] ** 2
    cd = q[..., 2] * q[..., 3]
    # return np.array(
    #     [
    #         [(1 - 2 * (cc + bb)), 2 * (ab + cd), 2 * (ac - bd)],
    #         [2 * (ab - cd), (1 - 2 * (cc + aa)), 2 * (bc + ad)],
    #         [2 * (ac + bd), 2 * (bc - ad), (1 - 2 * (bb + aa))],
    #     ]
    # )

    out = np.empty(q.shape[:-1] + (3, 3))
    out[..., 0, 0] = (1 - 2 * (cc + bb))
    out[..., 0, 1] = 2 * (ab + cd)
    out[..., 0, 2] = 2 * (ac - bd)
    out[..., 1, 0] = 2 * (ab - cd)
    out[..., 1, 1] = (1 - 2 * (cc + aa))
    out[..., 1, 2] = 2 * (bc + ad)
    out[..., 2, 0] = 2 * (ac + bd)
    out[..., 2, 1] = 2 * (bc - ad)
    out[..., 2, 2] = (1 - 2 * (bb + aa))
    return out


def R2q(R: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """
    Converts attitude matrix to vector-first attitude quaternion

    Parameters
    ----------
    R: ndarray
        (..., 3, 3) attitude matrix

    Returns
    -------
    q: ndarray
        (..., 4) vector-first attitude quaternion
    """

    # Check if a single input or multiple
    single = R.ndim < 3
    if single:
        R = R.reshape((1, 3, 3))

    rt = np.array(
        np.stack(
            [
                1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2],
                1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2],
                1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2],
                1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2],
            ],
            axis=-1,
        )
    )

    # Get max indices and values
    mx = rt.argmax(axis=-1)
    rtm = np.take_along_axis(rt, np.expand_dims(mx, axis=-1), axis=-1).squeeze(axis=-1)

    q = np.empty(rtm.shape + (4,))
    qm = 0.5 * (rtm**0.5)

    mask = mx == 0
    if np.any(mask):
        q[mask, 0] = qm[mask]
        q[mask, 1] = (R[mask, 0, 1] + R[mask, 1, 0]) / (4.0 * qm[mask])
        q[mask, 2] = (R[mask, 0, 2] + R[mask, 2, 0]) / (4.0 * qm[mask])
        q[mask, 3] = (R[mask, 1, 2] - R[mask, 2, 1]) / (4.0 * qm[mask])

    mask = mx == 1
    if np.any(mask):
        q[mask, 0] = (R[mask, 0, 1] + R[mask, 1, 0]) / (4.0 * qm[mask])
        q[mask, 1] = qm[mask]
        q[mask, 2] = (R[mask, 1, 2] + R[mask, 2, 1]) / (4.0 * qm[mask])
        q[mask, 3] = (R[mask, 2, 0] - R[mask, 0, 2]) / (4.0 * qm[mask])

    mask = mx == 2
    if np.any(mask):
        q[mask, 0] = (R[mask, 0, 2] + R[mask, 2, 0]) / (4.0 * qm[mask])
        q[mask, 1] = (R[mask, 1, 2] + R[mask, 2, 1]) / (4.0 * qm[mask])
        q[mask, 2] = qm[mask]
        q[mask, 3] = (R[mask, 0, 1] - R[mask, 1, 0]) / (4.0 * qm[mask])

    mask = mx == 3
    if np.any(mask):
        q[mask, 0] = (R[mask, 1, 2] - R[mask, 2, 1]) / (4.0 * qm[mask])
        q[mask, 1] = (R[mask, 2, 0] - R[mask, 0, 2]) / (4.0 * qm[mask])
        q[mask, 2] = (R[mask, 0, 1] - R[mask, 1, 0]) / (4.0 * qm[mask])
        q[mask, 3] = qm[mask]

    return q[0] if single else q


def W(q: np.ndarray):
    """
    Calculates the quaternion rate matrix, i.e. W(q) in:

    qDot = 0.5 * W(q) * wb

    where wb is the angular velocity, expressed in the local frame

    Parameters:
    q: ndarray
        (..., 3) vector

    Returns:
    W: ndarray
        (..., 3,3) skew symmetric matrix of vector
    """
    out = np.empty(q.shape[:-1] + (4, 3))

    out[..., 0, 0] = q[..., 3]
    out[..., 0, 1] = -q[..., 2]
    out[..., 0, 2] = q[..., 1]
    out[..., 1, 0] = q[..., 2]
    out[..., 1, 1] = q[..., 3]
    out[..., 1, 2] = -q[..., 0]
    out[..., 2, 0] = -q[..., 1]
    out[..., 2, 1] = q[..., 0]
    out[..., 2, 2] = q[..., 3]
    out[..., 3, :] = -q[..., :3]
    return out


def rotate_vecs(q, v):
    return (q2R(q) @ v[..., None])[..., 0]
