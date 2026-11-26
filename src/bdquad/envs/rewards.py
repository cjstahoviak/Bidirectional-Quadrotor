"""Controller-free task reward (DESIGN.md section 5, DECISIONS.md D9/D10/D24).

No term references the geometric controller, its gains, or its desired
attitude. Tracking terms are bounded positive kernels (see RewardWeights for
why -- the quadratic-penalty formulation made early termination optimal, and
the first training run proved it); actuation is priced through action
magnitude, action rate, and a rotor-power proxy ``sum |w|^3`` -- the
physically meaningful cost, which under the blade mechanism automatically
makes reverse thrust expensive (more |w| for the same |T| when alpha < 1).

Shape: two position kernels (fine + coarse) so the positional gradient
neither vanishes far from the target nor flattens near it; a velocity kernel;
uprightness as ``(1 + cos_tilt) / 2`` in [0, 1]. All tracking terms peak at
the task's goal state and are bounded by ``RewardWeights.max_step_reward``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..dynamics import quaternion as quat
from ..dynamics.rigidbody import P, Q, V, WB, WR
from .types import EnvParams

__all__ = ["reward_terms", "reward_total"]


def reward_terms(
    x: Array,
    action: Array,
    prev_action: Array,
    task_state,
    term_fail: Array,
    success: Array,
    params: EnvParams,
) -> dict[str, Array]:
    """Per-component breakdown; keys match RewardWeights fields."""
    w = params.reward
    ep = task_state.target_pos - x[P]
    ev = task_state.target_vel - x[V]
    wb = x[WB]
    if params.act.omega_ref is not None:
        # Matched authority only (D40): actions are commands in units of the
        # configuration's own ceiling, and the costs price them in reference
        # units. Free authority takes neither branch nor an extra operation.
        k = params.act.command_scale
        action, prev_action = action * k, prev_action * k
    da = action - prev_action
    cos_tilt = quat.q2R(x[Q])[2, 2]
    power = jnp.sum(jnp.abs(x[WR]) ** 3) / (4.0 * params.act.omega_norm**3)

    d2 = jnp.dot(ep, ep)
    pos_kernel = 0.75 * jnp.exp(-d2 / w.pos_sigma**2) + 0.25 * jnp.exp(
        -d2 / w.pos_sigma_coarse**2
    )
    vel_kernel = jnp.exp(-jnp.dot(ev, ev) / w.vel_sigma**2)

    return {
        "pos": w.pos * pos_kernel,
        "vel": w.vel * vel_kernel,
        "upright": w.upright * 0.5 * (1.0 + cos_tilt),
        "rate": -w.rate * jnp.dot(wb, wb),
        "action": -w.action * jnp.dot(action, action),
        "action_rate": -w.action_rate * jnp.dot(da, da),
        "power": -w.power * power,
        "crash": jnp.where(term_fail & ~success, -w.crash, 0.0),
    }


def reward_total(
    x: Array,
    action: Array,
    prev_action: Array,
    task_state,
    term_fail: Array,
    success: Array,
    params: EnvParams,
) -> Array:
    terms = reward_terms(
        x, action, prev_action, task_state, term_fail, success, params
    )
    return sum(terms.values())
