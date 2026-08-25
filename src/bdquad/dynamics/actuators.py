"""Rotor actuation in omega-space -- the model that defines this study.

Thrust is **not** a direct action. Each rotor carries a signed angular rate
``w`` as part of the environment state, driven by a first-order lag::

    wdot = (w_cmd - w) / tau_motor
    T(w) = ct(w) * w|w|
    Q(w) = cq(w) * w|w|

Because ``w`` must physically traverse zero, a *reversal* is expensive relative
to a *trim change*. At the default parameters (hover at w ~ 1274 rad/s,
tau = 30 ms) a full hover-to-reverse-hover swing needs dw ~ 2550 rad/s and
settles in roughly 3 tau ~ 90 ms, about nine 100 Hz control steps, against one
step for a small same-sign adjustment. A thrust-space actuator model erases
that order-of-magnitude asymmetry and would substantially overstate the benefit
of bidirectionality.

Two mechanisms realise the reverse-thrust fraction ``alpha``. They are matched
so peak reverse thrust is ``alpha * T_max`` under **both**, leaving only the
transient different -- which makes them a controlled comparison rather than two
unrelated models:

``"blade"`` -- blade asymmetry (a cambered prop run backwards)
    Symmetric rate range, degraded reverse coefficients::

        w in [-w_max, +w_max],  ct_rev = alpha * ct_fwd,  cq_rev = alpha_Q * cq_fwd

    Reaching peak reverse thrust costs the **full** rate travel to ``-w_max``.

``"rate"`` -- commutation ceiling (ESC / sensorless timing limit)
    Unchanged coefficients, capped reverse rate::

        w in [-sqrt(alpha) * w_max, +w_max],  ct_rev = ct_fwd

    Reaching peak reverse thrust costs only ``sqrt(alpha)`` of the travel.

Which mechanism reverses *faster* is not the obvious one, and was measured
rather than assumed (``scripts/phase1_actuator_report.py``). ``"blade"`` is
faster: it commands a swing all the way to ``-w_max``, so the first-order lag
drives the rate harder, and it reaches any given reverse thrust sooner despite
needing more travel to get there. At alpha = 0.3 it crosses zero thrust in
12 ms against 19 ms, and reaches -0.15 T_max in 49 ms against 56 ms.

What ``"blade"`` pays for that speed is rotor power. Producing reverse thrust
``T_r`` needs ``|w| = sqrt(T_r / (alpha ct))`` under ``"blade"`` but only
``sqrt(T_r / ct)`` under ``"rate"``, so at equal reverse thrust the blade
mechanism costs ``alpha^(-3/2)`` times as much ``|w|^3`` -- a factor of 6 at
alpha = 0.3. The two mechanisms therefore trade transient speed against
energetic cost, which is what makes running both a genuine robustness check
rather than a duplicated experiment.

Degenerate case: at ``alpha = 0`` the blade mechanism would otherwise permit
negative ``w`` that produces drag torque but no thrust, which is unphysical.
``alpha = 0`` therefore always clamps ``w >= 0`` under either mechanism.

Action encoding
---------------
The action-to-rate map is **piecewise linear and alpha-independent on the
forward half**::

    w_cmd = a * w_max        for a >= 0
    w_cmd = -a * w_min       for a <  0

so ``a = 0`` means "rotor stopped" and ``a = 0.6`` means the same physical rate
at every alpha. Morphology changes only which negative actions are reachable,
never what a given action means. This matters: a naive affine map onto
``[w_min, w_max]`` would place the neutral action at ``T_max/4`` when
``alpha = 0`` but at zero thrust when ``alpha = 1``, so an untrained
zero-mean policy would begin at a hover in one configuration and in free-fall
in the other -- a confound in the initial conditions of the very comparison the
study is about. With this map the policy class is identical across alpha and a
single shared hover bias initialises every configuration the same way.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .params import ActuatorParams

__all__ = [
    "omega_limits",
    "thrust_from_omega",
    "torque_from_omega",
    "omega_cmd_from_action",
    "action_from_omega",
    "omega_dot",
    "hover_action",
]


def _alpha4(act: ActuatorParams) -> Array:
    """Broadcast ``alpha`` to a ``(4,)`` per-rotor vector."""
    return jnp.broadcast_to(jnp.asarray(act.alpha), (4,))


def _alphaQ4(act: ActuatorParams) -> Array:
    return jnp.broadcast_to(jnp.asarray(act.alpha_Q), (4,))


def omega_limits(act: ActuatorParams) -> tuple[Array, Array]:
    """Per-rotor ``(w_min, w_max)``, shapes ``(4,)``.

    ``w_min <= 0 <= w_max``. Both mechanisms agree at ``alpha = 0``
    (``w_min = 0``) and at ``alpha = 1`` (``w_min = -w_max``).
    """
    alpha = _alpha4(act)
    hi = jnp.full((4,), act.omega_max)
    if act.mechanism == "rate":
        lo = -jnp.sqrt(alpha) * act.omega_max
    else:  # "blade"
        # alpha == 0 collapses to the unidirectional envelope; see module docs.
        lo = jnp.where(alpha > 0.0, -act.omega_max, 0.0)
    return lo, hi


def _coeffs(act: ActuatorParams) -> tuple[Array, Array]:
    """Per-rotor ``(ct_rev, cq_rev)``; forward coefficients are unchanged."""
    if act.mechanism == "rate":
        ct_rev = jnp.full((4,), act.ct_fwd)
        cq_rev = jnp.full((4,), act.cq_fwd)
    else:  # "blade"
        ct_rev = _alpha4(act) * act.ct_fwd
        cq_rev = _alphaQ4(act) * act.cq_fwd
    return ct_rev, cq_rev


def thrust_from_omega(omega: Array, act: ActuatorParams) -> Array:
    """Per-rotor thrust [N] from signed rate. ``(..., 4) -> (..., 4)``."""
    ct_rev, _ = _coeffs(act)
    ct = jnp.where(omega >= 0.0, act.ct_fwd, ct_rev)
    return ct * omega * jnp.abs(omega)


def torque_from_omega(omega: Array, act: ActuatorParams) -> Array:
    """Per-rotor aerodynamic drag torque [N m]. ``(..., 4) -> (..., 4)``.

    Computed from ``omega`` directly rather than scaled off thrust: under the
    blade mechanism the torque-to-thrust ratio in reverse is
    ``alpha_Q / alpha`` times its forward value, so yaw authority and thrust
    authority degrade independently. Deriving torque from thrust would silently
    force ``alpha_Q == alpha``.
    """
    _, cq_rev = _coeffs(act)
    cq = jnp.where(omega >= 0.0, act.cq_fwd, cq_rev)
    return cq * omega * jnp.abs(omega)


def omega_cmd_from_action(action: Array, act: ActuatorParams) -> Array:
    """Map normalised action in ``[-1, 1]^4`` to commanded rate. ``(..., 4)``.

    Piecewise linear and alpha-independent for ``a >= 0``; see module docstring.
    """
    lo, hi = omega_limits(act)
    a = jnp.clip(action, -1.0, 1.0)
    return jnp.where(a >= 0.0, a * hi, -a * lo)


def action_from_omega(omega: Array, act: ActuatorParams) -> Array:
    """Inverse of :func:`omega_cmd_from_action`. ``(..., 4)``.

    Reverse rates map back to zero when ``w_min == 0`` (the unidirectional
    case), since no negative action is reachable there.
    """
    lo, hi = omega_limits(act)
    safe_lo = jnp.where(lo < 0.0, lo, -1.0)  # avoid 0/0 where reverse is absent
    neg = jnp.where(lo < 0.0, -omega / safe_lo, 0.0)
    return jnp.where(omega >= 0.0, omega / hi, neg)


def omega_dot(omega: Array, omega_cmd: Array, act: ActuatorParams) -> Array:
    """First-order rotor lag. ``(..., 4) -> (..., 4)``.

    The lag contracts toward a command already inside ``[w_min, w_max]``, so a
    state initialised in range stays in range without explicit clipping.
    """
    return (omega_cmd - omega) / act.tau_motor


def hover_action(hover_omega_value: Array, act: ActuatorParams) -> Array:
    """Action holding a hover. Identical across alpha by construction.

    Use this to bias a policy's initial output so that every alpha starts from
    the same physical condition.
    """
    return jnp.broadcast_to(hover_omega_value / act.omega_max, (4,))


def thrust_limits(act: ActuatorParams) -> tuple[Array, Array]:
    """Per-rotor achievable thrust box ``(T_lo, T_hi)``, shapes ``(4,)``.

    By the matched-envelope construction (and pinned by
    ``test_peak_reverse_thrust_is_alpha_times_t_max``) this is
    ``[-alpha * T_max, +T_max]`` under **both** mechanisms, so consumers such
    as the control allocator never need to know which mechanism is active.
    """
    lo_w, hi_w = omega_limits(act)
    return thrust_from_omega(lo_w, act), thrust_from_omega(hi_w, act)


def omega_from_thrust(thrust: Array, act: ActuatorParams) -> Array:
    """Signed inverse of :func:`thrust_from_omega`. ``(..., 4) -> (..., 4)``.

    Maps an achievable per-rotor thrust to the steady-state rate producing it.
    Reverse thrust uses the mechanism's reverse coefficient; at ``alpha = 0``
    no reverse thrust is achievable and negative inputs map to a stopped
    rotor. Inputs are clipped into the achievable box first, so callers may
    pass the raw output of an allocator without pre-clipping.
    """
    lo_T, hi_T = thrust_limits(act)
    t = jnp.clip(thrust, lo_T, hi_T)
    ct_rev, _ = _coeffs(act)
    fwd = jnp.sqrt(jnp.maximum(t, 0.0) / act.ct_fwd)
    # Where reverse is impossible (ct_rev == 0 at alpha = 0 under "blade",
    # or lo_T == 0), t has been clipped to >= 0 and the reverse branch is
    # unselected; the guarded denominator only prevents NaN in that branch.
    safe_ct = jnp.where(ct_rev > 0.0, ct_rev, 1.0)
    rev = -jnp.sqrt(jnp.maximum(-t, 0.0) / safe_ct)
    return jnp.where(t >= 0.0, fwd, rev)
