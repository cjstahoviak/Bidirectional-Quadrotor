"""Waypoints: fly through a still target that teleports on capture (D36).

The target is stationary. When the vehicle comes within ``r_capture`` of it
(intercept's proximity test, no contact simulation) the target teleports to
the captured point plus an isotropic random vector of length uniform in
``[seg_min, seg_max]``; the first target is placed the same way from the
origin, where the vehicle spawns. Capture is a *non-terminal* event -- the
episode runs its full horizon and the score is the number of captures, so
time is priced by the horizon itself and speed is the objective.

Every segment is drawn from the same isotropic distribution, so upward,
downward and level segments are equally frequent by construction. The task
state carries the current segment's elevation cosine and the step of the
last capture, so ``evaluate`` can stratify segment time by segment
direction -- the downward bin is where reverse authority can act (free fall
at alpha = 0 against ``(1 + TWR * alpha) g``), the others are controls.

Reward and observation are intercept's (``pursuit_reward``,
``pursuit_obs``; weights from ``InterceptConfig``), with the capture bonus
paid per capture. The policy sees only the current waypoint: each teleport
is a step change in the demanded acceleration at a time and in a direction
the policy cannot anticipate, which is what makes response time matter.

Teleports draw from a PRNG key carried in the task state and split from the
reset key, so an episode is reproducible from its reset key alone.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from ...dynamics.rigidbody import P
from ..types import EnvParams, Task
from .intercept import pursuit_obs, pursuit_reward

__all__ = ["WaypointsTaskState", "WAYPOINTS", "ELEVATION_COS", "elevation_bin"]

#: |cos| above this puts a segment in the up / down bin (elevation beyond
#: 30 degrees); uniform directions give 25% up, 50% level, 25% down.
ELEVATION_COS = 0.5


def elevation_bin(cos_z: Array) -> Array:
    """0 = down, 1 = level, 2 = up, from the segment's unit z-component."""
    return jnp.where(cos_z < -ELEVATION_COS, 0, jnp.where(cos_z > ELEVATION_COS, 2, 1))


@struct.dataclass
class WaypointsTaskState:
    target_pos: Array  # (3,)
    target_vel: Array  # (3,) zeros: the target is still
    key: Array  # PRNGKey for the remaining teleports (split from the reset key)
    count: Array  # () int32, waypoints captured this episode
    t: Array  # () int32, steps since episode start
    t_last: Array  # () int32, step of the last capture (0 at reset)
    cur_cos: Array  # () z-component of the current segment's unit vector
    captured: Array  # () bool, a capture happened on this step


def _segment(key: Array, cfg) -> tuple[Array, Array]:
    """Isotropic segment vector with length in [seg_min, seg_max], and its
    unit z-component."""
    k_dir, k_r = jax.random.split(key)
    v = jax.random.normal(k_dir, (3,))
    u = v / jnp.maximum(jnp.linalg.norm(v), 1e-9)
    r = jax.random.uniform(k_r, (), minval=cfg.seg_min, maxval=cfg.seg_max)
    return u * r, u[2]


def _reset(key: Array, params: EnvParams) -> WaypointsTaskState:
    k_seg, k_next = jax.random.split(key)
    d, cz = _segment(k_seg, params.waypoints)
    return WaypointsTaskState(
        target_pos=d,
        target_vel=jnp.zeros(3),
        key=k_next,
        count=jnp.zeros((), jnp.int32),
        t=jnp.zeros((), jnp.int32),
        t_last=jnp.zeros((), jnp.int32),
        cur_cos=cz,
        captured=jnp.zeros((), bool),
    )


def _step(ts: WaypointsTaskState, x: Array, params: EnvParams) -> WaypointsTaskState:
    cfg = params.waypoints
    t = ts.t + 1
    hit = jnp.linalg.norm(ts.target_pos - x[P]) < cfg.r_capture
    k_seg, k_next = jax.random.split(ts.key)
    d, cz = _segment(k_seg, cfg)
    return ts.replace(
        target_pos=jnp.where(hit, ts.target_pos + d, ts.target_pos),
        key=jnp.where(hit, k_next, ts.key),
        count=ts.count + hit.astype(jnp.int32),
        t=t,
        t_last=jnp.where(hit, t, ts.t_last),
        cur_cos=jnp.where(hit, cz, ts.cur_cos),
        captured=hit,
    )


def _reward(x, action, prev_action, ts, term_fail, success, params) -> Array:
    del success  # capture never terminates; the bonus is paid per capture
    return pursuit_reward(x, action, prev_action, ts, term_fail, ts.captured, params)


def _vehicle_center(ts: WaypointsTaskState) -> Array:
    return jnp.zeros(3)


def _captured(ts: WaypointsTaskState) -> Array:
    return ts.captured


WAYPOINTS = Task(
    name="waypoints",
    reset=_reset,
    step=_step,
    obs=pursuit_obs,
    obs_dim=2,
    reward=_reward,
    vehicle_center=_vehicle_center,
    captured=_captured,
)
