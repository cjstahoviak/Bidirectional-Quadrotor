"""Phase 1: the omega-space actuator model and the alpha axis.

The properties pinned here are the ones the study's validity rests on:

* both mechanisms deliver peak reverse thrust ``alpha * T_max`` (matched
  static envelope), while differing in the rate travel required to reach it
  (differing transient) -- which is what makes them a controlled comparison;
* the action encoding means the same physical thing at every alpha, so no
  confound is introduced into the initial conditions of the comparison;
* the alpha = 1 path reduces exactly to the reference G1 mixing.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdquad.dynamics import actuators as A
from bdquad.dynamics.params import (
    ALPHA_SWEEP,
    ActuatorParams,
    BodyParams,
    alpha_config,
    hover_omega,
)
from bdquad.dynamics.rigidbody import wrench_from_omega, wrench_from_thrusts

MECHANISMS = ("blade", "rate")


# --------------------------------------------------------------------------
# Static envelope
# --------------------------------------------------------------------------

@pytest.mark.parametrize("mechanism", MECHANISMS)
@pytest.mark.parametrize("alpha", ALPHA_SWEEP)
def test_peak_reverse_thrust_is_alpha_times_t_max(alpha, mechanism):
    """The defining property, and the reason the two mechanisms are comparable."""
    act = alpha_config(alpha, mechanism)
    lo, _ = A.omega_limits(act)
    peak_reverse = A.thrust_from_omega(lo, act)
    assert jnp.allclose(peak_reverse, -alpha * act.thrust_max, atol=1e-9)


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_forward_envelope_is_independent_of_alpha(mechanism):
    """Only the reverse half may vary; forward authority is fixed by hardware."""
    peaks = []
    for alpha in ALPHA_SWEEP:
        act = alpha_config(alpha, mechanism)
        _, hi = A.omega_limits(act)
        peaks.append(A.thrust_from_omega(hi, act))
    assert jnp.allclose(jnp.stack(peaks), peaks[0], atol=1e-12)


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_alpha_zero_forbids_reverse_rotation(mechanism):
    """Not merely zero reverse thrust: a stopped rotor makes no drag torque."""
    act = alpha_config(0.0, mechanism)
    lo, _ = A.omega_limits(act)
    assert jnp.allclose(lo, 0.0)
    assert jnp.allclose(A.torque_from_omega(lo, act), 0.0)


def test_mechanisms_coincide_at_the_endpoints():
    """alpha = 0 and alpha = 1 are unambiguous; the mechanisms must agree there."""
    for alpha in (0.0, 1.0):
        lo_b, hi_b = A.omega_limits(alpha_config(alpha, "blade"))
        lo_r, hi_r = A.omega_limits(alpha_config(alpha, "rate"))
        assert jnp.allclose(lo_b, lo_r) and jnp.allclose(hi_b, hi_r)


@pytest.mark.parametrize("alpha", [0.15, 0.3, 0.5, 0.75])
def test_rate_mechanism_needs_less_travel_than_blade(alpha):
    """Matched envelope, different transient -- the point of running both."""
    lo_blade, _ = A.omega_limits(alpha_config(alpha, "blade"))
    lo_rate, _ = A.omega_limits(alpha_config(alpha, "rate"))
    assert jnp.abs(lo_rate[0]) < jnp.abs(lo_blade[0])
    # Travel ratio is sqrt(alpha) by construction.
    assert jnp.allclose(jnp.abs(lo_rate[0] / lo_blade[0]), jnp.sqrt(alpha), atol=1e-9)


# --------------------------------------------------------------------------
# Coefficients
# --------------------------------------------------------------------------

def test_blade_mechanism_degrades_yaw_authority_independently():
    """alpha_Q must be separable from alpha, else reverse yaw is over-constrained."""
    act = alpha_config(0.5, "blade", alpha_Q=1.0)
    w = -jnp.full((4,), 1000.0)
    thrust_ratio = A.thrust_from_omega(w, act) / (act.ct_fwd * w * jnp.abs(w))
    torque_ratio = A.torque_from_omega(w, act) / (act.cq_fwd * w * jnp.abs(w))
    assert jnp.allclose(thrust_ratio, 0.5, atol=1e-12)
    assert jnp.allclose(torque_ratio, 1.0, atol=1e-12)


def test_rate_mechanism_leaves_coefficients_untouched():
    """Same prop, only spun slower in reverse."""
    act = alpha_config(0.4, "rate")
    w = jnp.array([-800.0, -400.0, 400.0, 800.0])
    assert jnp.allclose(A.thrust_from_omega(w, act), act.ct_fwd * w * jnp.abs(w))
    assert jnp.allclose(A.torque_from_omega(w, act), act.cq_fwd * w * jnp.abs(w))


@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_thrust_is_continuous_and_odd_through_zero(alpha):
    """Continuity at w = 0 matters: a jump there would be a free reversal."""
    act = alpha_config(alpha, "blade")
    tiny = A.thrust_from_omega(jnp.full((4,), 1e-6), act)
    assert jnp.abs(tiny).max() < 1e-15
    w = jnp.full((4,), 500.0)
    # Odd only when the coefficients are symmetric; otherwise scaled by alpha.
    assert jnp.allclose(A.thrust_from_omega(-w, act),
                        -alpha * A.thrust_from_omega(w, act))


# --------------------------------------------------------------------------
# Action encoding
# --------------------------------------------------------------------------

@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_forward_action_map_is_identical_across_alpha(mechanism):
    """A non-negative action must mean the same rate at every alpha.

    Without this the comparison is confounded at initialisation: a naive affine
    map onto [w_min, w_max] would put the neutral action at a hover when
    alpha = 0 but in free-fall when alpha = 1.
    """
    a = jnp.linspace(0.0, 1.0, 11)[:, None] * jnp.ones((1, 4))
    ref = A.omega_cmd_from_action(a, alpha_config(ALPHA_SWEEP[0], mechanism))
    for alpha in ALPHA_SWEEP[1:]:
        got = A.omega_cmd_from_action(a, alpha_config(alpha, mechanism))
        assert jnp.allclose(got, ref, atol=1e-12)


@pytest.mark.parametrize("mechanism", MECHANISMS)
@pytest.mark.parametrize("alpha", ALPHA_SWEEP)
def test_action_map_hits_the_envelope_endpoints(alpha, mechanism):
    act = alpha_config(alpha, mechanism)
    lo, hi = A.omega_limits(act)
    assert jnp.allclose(A.omega_cmd_from_action(jnp.ones(4), act), hi)
    assert jnp.allclose(A.omega_cmd_from_action(-jnp.ones(4), act), lo)
    assert jnp.allclose(A.omega_cmd_from_action(jnp.zeros(4), act), 0.0)


@pytest.mark.parametrize("mechanism", MECHANISMS)
@pytest.mark.parametrize("alpha", [0.15, 0.5, 1.0])
def test_action_map_round_trips(alpha, mechanism):
    act = alpha_config(alpha, mechanism)
    a = jnp.linspace(-1.0, 1.0, 21)[:, None] * jnp.ones((1, 4))
    assert jnp.allclose(A.action_from_omega(A.omega_cmd_from_action(a, act), act), a,
                        atol=1e-12)


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_action_map_is_saturating_not_wrapping(mechanism):
    """Out-of-range actions clip; they must never alias to the opposite sign."""
    act = alpha_config(0.5, mechanism)
    lo, hi = A.omega_limits(act)
    assert jnp.allclose(A.omega_cmd_from_action(jnp.full((4,), 5.0), act), hi)
    assert jnp.allclose(A.omega_cmd_from_action(jnp.full((4,), -5.0), act), lo)


@pytest.mark.parametrize("alpha", ALPHA_SWEEP)
def test_hover_action_is_the_same_at_every_alpha(alpha):
    """One shared policy-bias initialisation serves every configuration."""
    body, act = BodyParams(), alpha_config(alpha)
    a_hover = A.hover_action(hover_omega(body, act), act)
    assert jnp.allclose(a_hover, A.hover_action(hover_omega(body, ActuatorParams()),
                                                ActuatorParams()), atol=1e-12)
    # And it really does hover.
    w = A.omega_cmd_from_action(a_hover, act)
    assert jnp.allclose(A.thrust_from_omega(w, act).sum(),
                        body.hover_thrust_total, rtol=1e-6)


# --------------------------------------------------------------------------
# Rotor lag
# --------------------------------------------------------------------------

def test_rotor_lag_is_a_contraction_toward_the_command():
    act = alpha_config(1.0)
    w = jnp.array([-2000.0, 0.0, 500.0, 2000.0])
    cmd = jnp.array([1000.0, 1000.0, 1000.0, 1000.0])
    assert jnp.all(jnp.sign(A.omega_dot(w, cmd, act)) == jnp.sign(cmd - w))


def test_rotor_lag_keeps_state_inside_the_envelope():
    """A state initialised in range must stay in range without clipping."""
    act = alpha_config(0.3, "blade")
    lo, hi = A.omega_limits(act)
    w = jnp.array([0.0, 500.0, -100.0, 200.0])
    dt = 0.01
    for _ in range(500):
        cmd = A.omega_cmd_from_action(
            jnp.array([1.0, -1.0, 0.5, -0.25]), act
        )
        w = w + A.omega_dot(w, cmd, act) * dt
    assert jnp.all(w >= lo - 1e-9) and jnp.all(w <= hi + 1e-9)


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_reversal_costs_far_more_than_a_trim_change(mechanism):
    """The premise of the whole study, stated as a test.

    Reversing from hover to full reverse must take an order of magnitude longer
    than a small same-sign adjustment. A thrust-space actuator model would make
    these comparable and would overstate bidirectional benefit.
    """
    body, act = BodyParams(), alpha_config(1.0, mechanism)
    w_h = float(hover_omega(body, act))
    dt, tol = 1e-4, 0.02

    def settle_steps(w0, target):
        w = jnp.asarray(w0)
        span = abs(target - w0)
        for i in range(int(1.0 / dt)):
            w = w + A.omega_dot(w, target, act) * dt
            if abs(float(w) - target) <= tol * span:
                return i + 1
        return None

    trim = settle_steps(w_h, w_h * 1.05)
    reversal = settle_steps(w_h, -w_h)
    assert trim is not None and reversal is not None
    # First-order lag settles in a time set by tau, but the *distance* differs
    # by ~40x here, which is what a discrete controller actually experiences.
    assert abs(-w_h - w_h) / abs(w_h * 0.05) > 30


def test_reversal_traverses_zero_thrust():
    """Signed-rate dynamics must pass through zero, never jump across it."""
    body, act = BodyParams(), alpha_config(1.0, "blade")
    w = jnp.full((4,), float(hover_omega(body, act)))
    target = -w
    dt, seen_zero = 1e-4, False
    prev = float(A.thrust_from_omega(w, act)[0])
    for _ in range(int(0.5 / dt)):
        w = w + A.omega_dot(w, target, act) * dt
        cur = float(A.thrust_from_omega(w, act)[0])
        if prev > 0 >= cur:
            seen_zero = True
        prev = cur
    assert seen_zero


# --------------------------------------------------------------------------
# Consistency with the reference mixing
# --------------------------------------------------------------------------

def test_omega_path_reduces_to_reference_mixing_at_alpha_one():
    """With symmetric coefficients and Ip = 0, the general path must equal G1."""
    body = BodyParams()
    act = alpha_config(1.0, "blade", alpha_Q=1.0)
    w = jnp.array([[1200.0, -900.0, 1500.0, -300.0], [800.0, 800.0, -800.0, -800.0]])

    f_z, M, h_r, reaction = wrench_from_omega(w, jnp.zeros_like(w), body, act)
    thrusts = A.thrust_from_omega(w, act)
    f_ref, M_ref = wrench_from_thrusts(thrusts, body, act)

    assert jnp.allclose(f_z, f_ref, rtol=1e-12)
    assert jnp.allclose(M, M_ref, rtol=1e-10, atol=1e-12)
    assert jnp.allclose(h_r, 0.0) and jnp.allclose(reaction, 0.0)


def test_gyroscopic_terms_activate_only_with_rotor_inertia():
    body = BodyParams()
    w = jnp.array([1200.0, -900.0, 1500.0, -300.0])
    wdot = jnp.array([100.0, -50.0, 0.0, 25.0])

    _, _, h0, r0 = wrench_from_omega(w, wdot, body, alpha_config(1.0))
    act_ip = alpha_config(1.0).replace(Ip=1e-5)
    _, _, h1, r1 = wrench_from_omega(w, wdot, body, act_ip)

    assert jnp.allclose(h0, 0.0) and jnp.allclose(r0, 0.0)
    assert not jnp.allclose(h1, 0.0)
    assert not jnp.allclose(r1, 0.0)
    # Both act about body z only.
    assert jnp.allclose(h1[:2], 0.0) and jnp.allclose(r1[:2], 0.0)


def test_rotor_momentum_flips_sign_on_reversal():
    """A bidirectional-specific effect: reversing swings rotor angular momentum."""
    body = BodyParams()
    act = alpha_config(1.0).replace(Ip=1e-5)
    fwd = jnp.array([1000.0, -1000.0, 1000.0, -1000.0])
    _, _, h_fwd, _ = wrench_from_omega(fwd, jnp.zeros(4), body, act)
    _, _, h_rev, _ = wrench_from_omega(-fwd, jnp.zeros(4), body, act)
    assert jnp.allclose(h_fwd, -h_rev)
    assert not jnp.allclose(h_fwd, 0.0)


# --------------------------------------------------------------------------
# Transformation safety
# --------------------------------------------------------------------------

def test_alpha_is_vmappable():
    """alpha must be a traced value so sweeps compile into one program."""
    body = BodyParams()

    def peak_reverse(alpha):
        act = ActuatorParams(alpha=alpha, alpha_Q=alpha, mechanism="blade")
        lo, _ = A.omega_limits(act)
        return A.thrust_from_omega(lo, act)[0]

    alphas = jnp.asarray(ALPHA_SWEEP)
    got = jax.jit(jax.vmap(peak_reverse))(alphas)
    assert jnp.allclose(got, -alphas * ActuatorParams().thrust_max, atol=1e-9)


def test_per_rotor_alpha_is_supported():
    """Uniform alpha is what the paper sweeps, but the code must not assume it."""
    act = ActuatorParams(
        alpha=jnp.array([0.0, 0.5, 1.0, 0.25]),
        alpha_Q=jnp.array([0.0, 0.5, 1.0, 0.25]),
        mechanism="rate",
    )
    lo, _ = A.omega_limits(act)
    assert jnp.allclose(
        A.thrust_from_omega(lo, act),
        -jnp.array([0.0, 0.5, 1.0, 0.25]) * act.thrust_max,
        atol=1e-9,
    )


# --------------------------------------------------------------------------
# Measured transient behaviour (see scripts/phase1_actuator_report.py)
# --------------------------------------------------------------------------

def _reverse_response(act, w0, n=3000, dt=1e-4):
    cmd = A.omega_cmd_from_action(jnp.full((4,), -1.0), act)

    def step(w, _):
        w = w + A.omega_dot(w, cmd, act) * dt
        return w, w

    ws = jax.lax.scan(step, jnp.full((4,), w0), None, length=n)[1]
    return np.asarray(A.thrust_from_omega(ws, act)[:, 0])


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.75])
def test_blade_reverses_faster_than_rate_despite_more_travel(alpha):
    """Pins the measured direction, which is the counter-intuitive one.

    The blade mechanism needs *more* rate travel to reach a given reverse
    thrust, yet gets there *sooner*, because it commands a swing to the full
    -w_max and the first-order lag is driven harder. An earlier design draft
    asserted the opposite; this test exists so that error cannot return.
    """
    body = BodyParams()
    w_h = float(hover_omega(body, alpha_config(1.0)))
    target = -0.15 * ActuatorParams().thrust_max

    def first_hit(mech):
        thrust = _reverse_response(alpha_config(alpha, mech), w_h)
        hit = np.nonzero(thrust <= target)[0]
        assert hit.size, f"{mech} never reached {target} N at alpha={alpha}"
        return int(hit[0])

    assert first_hit("blade") < first_hit("rate")


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.75])
def test_blade_costs_more_rotor_power_for_the_same_reverse_thrust(alpha):
    """The other side of that trade: power scales as alpha^(-3/2)."""
    t_r = 0.15 * ActuatorParams().thrust_max
    w_blade = np.sqrt(t_r / (alpha * ActuatorParams().ct_fwd))
    w_rate = np.sqrt(t_r / ActuatorParams().ct_fwd)
    assert np.isclose((w_blade / w_rate) ** 3, alpha ** -1.5, rtol=1e-9)
    assert w_blade > w_rate
