"""Observation construction.

Design notes (DESIGN.md section 4.3, DECISIONS.md D12):

* Position enters as the **error to the target**, never absolutely, so hover,
  track and intercept share one observation structure and the policy cannot
  overfit to a world origin.
* Attitude enters as the **rotation matrix**, not the quaternion, avoiding the
  double-cover discontinuity (q and -q are the same rotation).
* Normalisation is **static** -- fixed characteristic scales, not running
  statistics. Running statistics would differ across alpha configurations and
  become a confound in the very comparison the study makes; fixed scales are
  identical across alpha by construction. The scales used (position bound,
  rate bound, omega_max) are all alpha-independent.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..dynamics import quaternion as quat
from ..dynamics.rigidbody import P, Q, V, WB, WR
from .types import EnvParams

__all__ = ["BASE_OBS_DIM", "observe"]

#: pos err (3) + vel err (3) + R (9) + body rates (3) + rotor rates (4) + prev action (4)
BASE_OBS_DIM = 26

# Characteristic velocity for normalisation [m/s]. Fixed, not tuned per run.
_VEL_SCALE = 10.0


def observe(x: Array, prev_action: Array, task_state, params: EnvParams) -> Array:
    """Base observation for one environment. ``(17,) -> (26,)``."""
    ep = task_state.target_pos - x[P]
    ev = task_state.target_vel - x[V]
    R = quat.q2R(x[Q])
    return jnp.concatenate(
        [
            ep / params.term.pos,
            ev / _VEL_SCALE,
            R.reshape(9),
            x[WB] / params.term.rate,
            x[WR] / params.act.omega_max,
            prev_action,
        ]
    )
