"""Intercept: capture a constant-velocity target; no contact simulation.

The target spawns on a random shell 3-4.5 m from the origin and flies a
straight line at 0.5-2.5 m/s; the vehicle spawns near the origin. Capture is
a purely geometric proximity test (``r_capture``): the episode ends as a
*successful* termination -- no value bootstrap, no crash penalty -- and the
relative speed at that instant is reported as ``info["capture_speed"]``, from
which the implied impulse ``m * v_rel`` follows. A target escaping beyond the
relative position bound ends the episode as an ordinary failure, so episodes
resolve as capture-or-miss well inside the horizon.

Reward (custom -- the hover kernels would score *shadowing* the target, and
with positive per-step shaping, shadowing forever would outscore capturing;
see InterceptConfig):

    r = w_prox * exp(-d^2 / prox_sigma^2)                    proximity
      + w_close * closing_speed / close_scale                pursuit shaping
      - action costs (identical to the default reward)       fairness (D10)
      + capture_bonus * 1[success] - crash * 1[failure]

Closing speed is ``-d(dist)/dt = (e_p . v_rel) / |e_p|``: positive while
approaching, negative while fleeing -- a pursuit gradient that exists from
the first step, long before the sparse capture bonus is ever seen.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from ...dynamics.rigidbody import P, V, WR
from ..types import EnvParams, Task

__all__ = ["InterceptTaskState", "INTERCEPT", "pursuit_obs", "pursuit_reward"]


@struct.dataclass
class InterceptTaskState:
    target_pos: Array  # (3,)
    target_vel: Array  # (3,) constant over the episode


def _unit(key: Array) -> Array:
    v = jax.random.normal(key, (3,))
    return v / jnp.maximum(jnp.linalg.norm(v), 1e-9)


def _reset(key: Array, params: EnvParams) -> InterceptTaskState:
    cfg = params.intercept
    k_dir, k_r, k_vdir, k_s = jax.random.split(key, 4)
    r = jax.random.uniform(k_r, (), minval=cfg.spawn_r_min, maxval=cfg.spawn_r_max)
    speed = jax.random.uniform(k_s, (), minval=cfg.speed_min, maxval=cfg.speed_max)
    return InterceptTaskState(
        target_pos=_unit(k_dir) * r,
        target_vel=_unit(k_vdir) * speed,
    )


def _step(ts: InterceptTaskState, x: Array, params: EnvParams) -> InterceptTaskState:
    del x
    return ts.replace(target_pos=ts.target_pos + ts.target_vel * params.dt)


def pursuit_obs(ts, x: Array) -> Array:
    """Task block shared by the pursuit tasks (intercept, waypoints):
    distance and closing speed to the target, static scales."""
    ep = ts.target_pos - x[P]
    ev = ts.target_vel - x[V]
    dist = jnp.linalg.norm(ep)
    closing = jnp.dot(ep, ev) / jnp.maximum(dist, 1e-6) * -1.0
    # closing as defined in the reward: -d(dist)/dt = (ep . v_rel)/|ep| with
    # v_rel = v - target_vel = -ev, hence the sign flip above.
    return jnp.stack([dist / 5.0, closing / 4.0])


def _success(ts: InterceptTaskState, x: Array, params: EnvParams) -> Array:
    return jnp.linalg.norm(ts.target_pos - x[P]) < params.intercept.r_capture


def pursuit_reward(x, action, prev_action, ts, crash, captured, params) -> Array:
    """Intercept's reward with the two events made explicit: ``crash``
    draws the penalty, ``captured`` the bonus. Waypoints shares it (D36) so
    the pursuit tasks price actuation identically and cannot drift apart."""
    cfg = params.intercept
    w = params.reward
    ep = ts.target_pos - x[P]
    v_rel = x[V] - ts.target_vel
    dist = jnp.linalg.norm(ep)
    closing = jnp.dot(ep, v_rel) / jnp.maximum(dist, 1e-6)

    if params.act.omega_ref is not None:  # matched authority only (D40)
        k = params.act.command_scale  # action costs in reference units
        action, prev_action = action * k, prev_action * k
    da = action - prev_action
    power = jnp.sum(jnp.abs(x[WR]) ** 3) / (4.0 * params.act.omega_norm**3)

    return (
        cfg.w_prox * jnp.exp(-(dist**2) / cfg.prox_sigma**2)
        + cfg.w_close * jnp.clip(closing / cfg.close_scale, -1.0, 1.0)
        - w.action * jnp.dot(action, action)
        - w.action_rate * jnp.dot(da, da)
        - w.power * power
        + jnp.where(captured, cfg.capture_bonus, 0.0)
        + jnp.where(crash, -w.crash, 0.0)
    )


def _reward(x, action, prev_action, ts, term_fail, success, params) -> Array:
    return pursuit_reward(
        x, action, prev_action, ts, term_fail & ~success, success, params
    )


def _vehicle_center(ts: InterceptTaskState) -> Array:
    return jnp.zeros(3)


INTERCEPT = Task(
    name="intercept",
    reset=_reset,
    step=_step,
    obs=pursuit_obs,
    obs_dim=2,
    success=_success,
    reward=_reward,
    vehicle_center=_vehicle_center,
)
