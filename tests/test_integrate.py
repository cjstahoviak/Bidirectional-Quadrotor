"""Integrators: order of accuracy, invariants, and why RK4 replaces Euler."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.dynamics.actuators import hover_action
from bdquad.dynamics.integrate import euler, renormalize_quaternion, rk4
from bdquad.dynamics.params import ActuatorParams, BodyParams, alpha_config, hover_omega
from bdquad.dynamics.rigidbody import N_STATE, N_STATE_RIGID, Q, WB, f13, f17


def _rigid_state(seed=0, n=8):
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.4, size=(n, N_STATE_RIGID))
    x[:, 6:10] /= np.linalg.norm(x[:, 6:10], axis=-1, keepdims=True)
    return jnp.asarray(x)


def _integrate(method, f, x, dt, n):
    def step(xi, _):
        xi = method(f, xi, dt)
        return xi, None

    return jax.lax.scan(step, x, None, length=n)[0]


# --------------------------------------------------------------------------
# Quaternion renormalisation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_state", [N_STATE_RIGID, N_STATE])
def test_renormalize_touches_only_the_quaternion_block(n_state):
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.normal(size=(5, n_state)))
    y = renormalize_quaternion(x)
    assert y.shape == x.shape
    assert jnp.allclose(jnp.linalg.norm(y[..., Q], axis=-1), 1.0)
    assert jnp.allclose(y[..., :6], x[..., :6])
    assert jnp.allclose(y[..., Q.stop:], x[..., Q.stop:])


# --------------------------------------------------------------------------
# Order of accuracy
# --------------------------------------------------------------------------

def test_rk4_is_fourth_order():
    body, act = BodyParams(), ActuatorParams()
    x0 = _rigid_state()
    u = jnp.asarray(np.random.default_rng(1).normal(scale=3.0, size=(8, 4)))
    f = lambda s: f13(s, u, body, act)

    T = 0.08
    ref = _integrate(rk4, f, x0, T / 2048, 2048)

    errs = []
    for n in (16, 32, 64):
        got = _integrate(rk4, f, x0, T / n, n)
        errs.append(float(jnp.abs(got - ref).max()))

    # Halving dt should cut the error by ~16x for a 4th-order scheme.
    for coarse, fine in zip(errs[:-1], errs[1:]):
        assert coarse / fine > 8.0, f"observed order too low: {errs}"


def test_euler_is_first_order():
    body, act = BodyParams(), ActuatorParams()
    x0 = _rigid_state()
    u = jnp.asarray(np.random.default_rng(1).normal(scale=3.0, size=(8, 4)))
    f = lambda s: f13(s, u, body, act)

    T = 0.08
    ref = _integrate(rk4, f, x0, T / 2048, 2048)
    e1 = float(jnp.abs(_integrate(euler, f, x0, T / 32, 32) - ref).max())
    e2 = float(jnp.abs(_integrate(euler, f, x0, T / 64, 64) - ref).max())
    assert 1.5 < e1 / e2 < 3.0  # ~2x, i.e. first order


def test_rk4_and_euler_agree_in_the_small_step_limit():
    body, act = BodyParams(), ActuatorParams()
    x0 = _rigid_state()
    u = jnp.asarray(np.random.default_rng(2).normal(scale=2.0, size=(8, 4)))
    f = lambda s: f13(s, u, body, act)
    a = _integrate(rk4, f, x0, 1e-6, 1000)
    b = _integrate(euler, f, x0, 1e-6, 1000)
    assert jnp.abs(a - b).max() < 1e-6


# --------------------------------------------------------------------------
# The reason for switching
# --------------------------------------------------------------------------

def test_euler_inflates_torque_free_rotation_and_rk4_does_not():
    """The concrete reason RK4 replaces the reference's forward Euler.

    With zero thrust the attitude dynamics are torque free, so rotational
    kinetic energy is conserved exactly. The default inertia is axisymmetric,
    which makes the transverse rates precess -- an oscillatory mode, and
    forward Euler is unconditionally energy-growing on those. An RL policy
    exploring aggressive attitudes will find and exploit that artifact.
    """
    body, act = BodyParams(), ActuatorParams()
    x = (
        jnp.zeros((1, N_STATE_RIGID))
        .at[:, 9].set(1.0)
        .at[:, WB].set(jnp.array([5.0, 0.0, 20.0]))
    )
    u = jnp.zeros((1, 4))
    f = lambda s: f13(s, u, body, act)

    energy = lambda st: float(jnp.sum(st[:, WB] ** 2 * body.inertia_diag))
    e0 = energy(x)

    dt, n = 0.01, 1000  # 10 s at the reference control rate
    e_euler = energy(_integrate(euler, f, x, dt, n))
    e_rk4 = energy(_integrate(rk4, f, x, dt, n))

    # Euler inflates by ~9 orders of magnitude here and reaches NaN by 20 s.
    assert e_euler / e0 > 100.0, f"expected Euler to blow up, got {e_euler / e0}"
    assert abs(e_rk4 / e0 - 1.0) < 1e-4, f"expected RK4 to conserve, got {e_rk4 / e0}"


# --------------------------------------------------------------------------
# Equilibrium
# --------------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_hover_is_a_fixed_point_of_the_full_model(alpha):
    """The shared hover action must hold a hover at every alpha."""
    body, act = BodyParams(), alpha_config(alpha)
    w_h = hover_omega(body, act)
    x = jnp.zeros((N_STATE,)).at[9].set(1.0).at[13:17].set(w_h)
    a = hover_action(w_h, act)

    f = lambda s: f17(s, a, body, act)
    assert jnp.abs(f(x)).max() < 1e-9

    x_end = _integrate(rk4, f, x, 0.01, 1000)
    assert jnp.abs(x_end - x).max() < 1e-6


def test_rotor_lag_is_stable_at_the_control_rate():
    """dt / tau ~ 0.33 at the defaults; well inside RK4's stability region."""
    body, act = BodyParams(), alpha_config(1.0)
    x = jnp.zeros((N_STATE,)).at[9].set(1.0)
    a = jnp.full((4,), 0.7)
    f = lambda s: f17(s, a, body, act)
    traj_end = _integrate(rk4, f, x, 0.01, 2000)
    w_final = traj_end[13:17]
    assert jnp.allclose(w_final, 0.7 * act.omega_max, rtol=1e-4)
