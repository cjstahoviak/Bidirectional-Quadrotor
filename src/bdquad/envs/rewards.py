"""Controller-free task reward (DESIGN.md section 5, DECISIONS.md D9/D10).

No term references the geometric controller, its gains, or its desired
attitude. Uprightness is expressed directly as ``1 - cos(tilt)``; actuation is
priced through action magnitude, action rate, and a rotor-power proxy
``sum |w|^3`` -- the physically meaningful cost, which under the blade
mechanism automatically makes reverse thrust expensive (more |w| for the same
|T| when alpha < 1).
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
    terminated: Array,
    params: EnvParams,
) -> dict[str, Array]:
    """Per-component breakdown; keys match RewardWeights fields."""
    w = params.reward
    ep = task_state.target_pos - x[P]
    ev = task_state.target_vel - x[V]
    wb = x[WB]
    da = action - prev_action
    cos_tilt = quat.q2R(x[Q])[2, 2]
    power = jnp.sum(jnp.abs(x[WR]) ** 3) / (4.0 * params.act.omega_max**3)

    return {
        "alive": w.alive * jnp.ones(()),
        "pos": -w.pos * jnp.dot(ep, ep),
        "vel": -w.vel * jnp.dot(ev, ev),
        "rate": -w.rate * jnp.dot(wb, wb),
        "tilt": -w.tilt * (1.0 - cos_tilt),
        "action": -w.action * jnp.dot(action, action),
        "action_rate": -w.action_rate * jnp.dot(da, da),
        "power": -w.power * power,
        "crash": jnp.where(terminated, -w.crash, 0.0),
    }


def reward_total(
    x: Array,
    action: Array,
    prev_action: Array,
    task_state,
    terminated: Array,
    params: EnvParams,
) -> Array:
    terms = reward_terms(x, action, prev_action, task_state, terminated, params)
    return sum(terms.values())
