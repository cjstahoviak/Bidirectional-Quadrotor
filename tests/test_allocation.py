"""Phase 4: constrained allocation and the classical baseline.

The optimality reference is SciPy's exact box-constrained least squares with
lexicographic weights -- the "batched QP" of the design plan, kept test-side
so the runtime path stays pure JAX. The comparison is semantic (priority
ordering), not bitwise: the cascade and a weighted QP agree on what matters
-- who gets sacrificed first -- without solving the identical objective.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import lsq_linear

from bdquad.control import ControllerGains, classical_action, wrench
from bdquad.control.allocation import allocate, wrench_of
from bdquad.dynamics.actuators import (
    hover_action,
    omega_from_thrust,
    thrust_from_omega,
    thrust_limits,
)
from bdquad.dynamics.params import ALPHA_SWEEP, BodyParams, alpha_config, hover_omega
from bdquad.dynamics.rigidbody import mixing_matrix
from bdquad.envs import HOVER, QuadEnv, default_env_params

BODY = BodyParams()


def random_wrenches(n, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(
        np.concatenate(
            [
                rng.uniform(-10, 50, (n, 1)),
                rng.normal(0, 1.5 * scale, (n, 2)),
                rng.normal(0, 0.4 * scale, (n, 1)),
            ],
            axis=1,
        )
    )


# ------------------------------------------------------- thrust inverse

@pytest.mark.parametrize("mechanism", ["blade", "rate"])
@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_omega_from_thrust_round_trips_on_the_box(alpha, mechanism):
    act = alpha_config(alpha, mechanism)
    lo, hi = thrust_limits(act)
    t = jnp.linspace(float(lo[0]), float(hi[0]), 101)[:, None] * jnp.ones((1, 4))
    back = thrust_from_omega(omega_from_thrust(t, act), act)
    assert jnp.abs(back - t).max() < 1e-12


def test_omega_from_thrust_clips_unachievable_reverse():
    """At alpha=0 a negative request maps to a stopped rotor, not NaN."""
    act = alpha_config(0.0)
    w = omega_from_thrust(jnp.array([[-5.0, -0.1, 0.0, 3.0]]), act)
    assert jnp.isfinite(w).all()
    assert float(w[0, 0]) == 0.0 and float(w[0, 1]) == 0.0
    assert float(w[0, 3]) > 0.0


# ----------------------------------------------------------- allocator

@pytest.mark.parametrize("alpha", ALPHA_SWEEP)
def test_allocation_is_exact_when_unconstrained_solution_fits(alpha):
    act = alpha_config(alpha)
    lo, hi = thrust_limits(act)
    G1 = np.asarray(mixing_matrix(BODY, act))
    rng = np.random.default_rng(1)
    # sample thrusts strictly inside the box, build their wrenches
    u = jnp.asarray(rng.uniform(np.asarray(lo) * 0.9, np.asarray(hi) * 0.9, (256, 4)))
    w = jnp.einsum("ij,nj->ni", jnp.asarray(G1), u)
    got = allocate(w, BODY, act)
    assert jnp.abs(got - u).max() < 1e-8


@pytest.mark.parametrize("alpha", [0.0, 0.15, 0.5, 1.0])
def test_allocation_always_lands_in_the_box(alpha):
    act = alpha_config(alpha)
    lo, hi = thrust_limits(act)
    u = allocate(random_wrenches(2048, scale=4.0), BODY, act)  # absurd demands
    assert bool((u >= lo - 1e-9).all()) and bool((u <= hi + 1e-9).all())
    assert jnp.isfinite(u).all()


@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_priority_matches_the_qp_reference_where_objectives_coincide(alpha):
    """Agreement with exact box-constrained least squares, per regime.

    Where the QP (weights xy >> z >> T) fully meets roll/pitch, the two
    objectives coincide and the cascade must meet it too, then match on yaw,
    then on collective. Where roll/pitch is infeasible the objectives differ
    by design -- the cascade preserves the torque axis (asserted separately in
    ``test_infeasible_attitude_preserves_the_torque_axis``) while the QP
    redistributes error between the axes to minimise the norm.
    """
    act = alpha_config(alpha)
    lo, hi = map(np.asarray, thrust_limits(act))
    G1 = np.asarray(mixing_matrix(BODY, act))
    W = np.diag([1.0, 1e3, 1e3, 30.0])

    # moderate wrenches so the feasible regime is actually exercised; the
    # saturated regime has its own test below with aggressive samples
    w = np.array(random_wrenches(160, seed=2, scale=0.3))  # writable copy
    w[:, 0] = np.abs(w[:, 0]) * 0.5  # keep collective demands modest too
    u_cascade = np.asarray(allocate(jnp.asarray(w), BODY, act))

    n_feasible = 0
    for k in range(len(w)):
        res = lsq_linear(W @ G1, W @ w[k], bounds=(lo, hi), tol=1e-12)
        err_qp = np.abs(G1 @ res.x - w[k])
        err_cs = np.abs(G1 @ u_cascade[k] - w[k])
        if err_qp[1:3].max() < 1e-7:  # attitude fully feasible for the QP
            n_feasible += 1
            assert err_cs[1:3].max() < 1e-6, (k, err_cs)
            if err_qp[3] < 1e-7:  # yaw also fully met
                assert err_cs[3] < 1e-6, (k, err_cs)
                # remaining freedom is collective: both clip into the same
                # interval, so the errors must agree
                assert err_cs[0] <= err_qp[0] + 1e-3, (k, err_cs, err_qp)
    assert n_feasible >= 50, "sample set no longer exercises the feasible regime"


@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_infeasible_attitude_preserves_the_torque_axis(alpha):
    """Under saturation the achieved (tau_x, tau_y) must be a nonnegative
    scaling of the command -- the rotation axis is preserved -- and the
    scaling must be maximal: no strictly larger factor is feasible."""
    from bdquad.control.allocation import _collective_interval

    act = alpha_config(alpha)
    lo, hi = thrust_limits(act)
    G1 = np.asarray(mixing_matrix(BODY, act))
    G1inv = np.linalg.inv(G1)

    w = np.asarray(random_wrenches(400, seed=5, scale=3.0))  # mostly infeasible
    u = np.asarray(allocate(jnp.asarray(w), BODY, act))
    ach = np.einsum("ij,nj->ni", G1, u)

    checked = 0
    for k in range(len(w)):
        cmd = w[k, 1:3]
        got = ach[k, 1:3]
        denom = float(np.dot(cmd, cmd))
        if denom < 1e-12:
            continue
        g = float(np.dot(got, cmd) / denom)
        perp = got - g * cmd
        assert np.abs(perp).max() < 1e-6, (k, cmd, got)
        assert -1e-9 <= g <= 1.0 + 1e-9
        if g < 1.0 - 1e-6:  # scaling engaged: verify maximality
            checked += 1
            u_att = G1inv[:, 1:3] @ cmd
            g_up = jnp.asarray((g + 1e-4) * u_att)
            t_lo, t_hi = _collective_interval(g_up, lo, hi)
            assert float(t_lo) > float(t_hi), (k, g)
    assert checked >= 20, "sample set no longer exercises saturation"


def test_collective_is_raised_to_buy_torque_headroom():
    """The anti-windup property: at low alpha, demanding torque with a small
    collective must *increase* collective rather than surrender attitude."""
    act = alpha_config(0.0)
    w = jnp.array([[0.5, 1.2, 0.0, 0.0]])  # tiny T, large roll torque
    u = allocate(w, BODY, act)
    achieved = wrench_of(u, BODY, act)[0]
    assert abs(float(achieved[1]) - 1.2) < 1e-8, "attitude must be met"
    assert float(achieved[0]) > 0.5 + 1e-3, "collective must rise to afford it"


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_impossible_attitude_scales_rather_than_wraps(alpha):
    act = alpha_config(alpha)
    w = jnp.array([[20.0, 50.0, -30.0, 5.0]])  # far beyond any envelope
    u = allocate(w, BODY, act)
    lo, hi = thrust_limits(act)
    assert bool((u >= lo - 1e-9).all()) and bool((u <= hi + 1e-9).all())
    ach = wrench_of(u, BODY, act)[0]
    # achieved roll/pitch keeps the commanded direction
    assert float(ach[1]) > 0 and float(ach[2]) < 0


def test_allocation_vmaps_over_alpha():
    def peak(alpha, w):
        act = alpha_config(1.0).replace(alpha=alpha, alpha_Q=alpha)
        return allocate(w, BODY, act)

    w = random_wrenches(8)
    alphas = jnp.asarray([0.0, 0.5, 1.0])
    out = jax.jit(jax.vmap(peak, (0, None)))(alphas, w)
    assert out.shape == (3, 8, 4)
    assert jnp.isfinite(out).all()


# ------------------------------------------------------------ baseline

def test_classical_action_is_normalised_and_finite():
    p = default_env_params(alpha=0.3)
    rng = np.random.default_rng(3)
    x = rng.normal(scale=0.5, size=(64, 17))
    x[:, 6:10] /= np.linalg.norm(x[:, 6:10], axis=1, keepdims=True)
    a = classical_action(jnp.asarray(x), p.body, p.act)
    assert a.shape == (64, 4)
    assert jnp.isfinite(a).all()
    assert float(jnp.abs(a).max()) <= 1.0 + 1e-9


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_baseline_holds_equilibrium_hover(alpha):
    """From the exact equilibrium the closed loop must stay put."""
    p = default_env_params(alpha=alpha)
    env = QuadEnv(HOVER)
    w_h = hover_omega(p.body, p.act)
    x = jnp.zeros((17,)).at[9].set(1.0).at[13:17].set(w_h)
    _, state = env.reset(jax.random.PRNGKey(0), p)
    state = state.replace(x=x, prev_action=hover_action(w_h, p.act))

    def step(carry, _):
        st, key = carry
        key, k = jax.random.split(key)
        a = classical_action(st.x[None], p.body, p.act)[0]
        _, st, _, done, info = env.step(k, st, a, p)
        return (st, key), (done, jnp.linalg.norm(st.x[0:3]))

    (_, _), (done, dist) = jax.lax.scan(
        step, (state, jax.random.PRNGKey(1)), None, length=500
    )
    assert not bool(done.any())
    assert float(dist.max()) < 0.05


def test_baseline_at_alpha_one_matches_unconstrained_controller_when_mild():
    """Inside the envelope the allocator is the identity, so the constrained
    pipeline reproduces the reference control law's thrusts exactly."""
    from bdquad.control import control

    p = default_env_params(alpha=1.0)
    rng = np.random.default_rng(4)
    x = rng.normal(scale=0.1, size=(64, 13))
    # genuinely mild attitudes: small perturbation of identity (normalising a
    # zero-mean Gaussian 4-vector would give a UNIFORM attitude -- the scale
    # cancels -- and uniform attitudes saturate a kr=200 controller)
    x[:, 6:9] *= 0.3
    x[:, 9] = 1.0
    x[:, 6:10] /= np.linalg.norm(x[:, 6:10], axis=1, keepdims=True)
    x[:, 10:13] *= 0.5
    x = jnp.asarray(x)
    u_ref = control(x, p.body, p.act)
    u_alloc = allocate(wrench(x, p.body), p.body, p.act)
    assert jnp.abs(u_ref - u_alloc).max() < 1e-8
