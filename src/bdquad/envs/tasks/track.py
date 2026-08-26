"""Track: follow a smooth, persistently-changing reference trajectory.

The target is a per-episode randomised sum of two sinusoids per axis::

    p_tgt(t) = sum_k A_k sin(w_k t + phi_k)        (per axis)

Velocity and acceleration are analytic, so the reference is exactly
consistent (no finite-difference drift), reproducible from the reset key
alone, and bounded by construction. The default kernel reward applies
unchanged -- position and velocity errors are already target-relative.

The task-specific observation block is the target's acceleration: position
and velocity error are in the base observation, and acceleration is the one
extra derivative a feedforward tracker needs (a real system would estimate
it). Nothing about the *future* trajectory is revealed.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from ..types import EnvParams, Task

__all__ = ["TrackTaskState", "TRACK", "track_reference"]

_K = 2  # harmonics per axis


@struct.dataclass
class TrackTaskState:
    target_pos: Array  # (3,)
    target_vel: Array  # (3,)
    target_acc: Array  # (3,)
    amp: Array  # (3, K)
    omega: Array  # (3, K)
    phase: Array  # (3, K)
    t: Array  # () seconds since episode start


def track_reference(
    amp: Array, omega: Array, phase: Array, t: Array
) -> tuple[Array, Array, Array]:
    """Analytic position, velocity, acceleration of the reference at ``t``."""
    arg = omega * t + phase
    pos = (amp * jnp.sin(arg)).sum(axis=-1)
    vel = (amp * omega * jnp.cos(arg)).sum(axis=-1)
    acc = (-amp * omega**2 * jnp.sin(arg)).sum(axis=-1)
    return pos, vel, acc


def _reset(key: Array, params: EnvParams) -> TrackTaskState:
    cfg = params.track
    k_a, k_w, k_p = jax.random.split(key, 3)
    amp = jax.random.uniform(k_a, (3, _K), minval=cfg.amp_min, maxval=cfg.amp_max)
    omega = jax.random.uniform(
        k_w, (3, _K), minval=cfg.omega_min, maxval=cfg.omega_max
    )
    phase = jax.random.uniform(k_p, (3, _K), minval=0.0, maxval=2.0 * jnp.pi)
    t = jnp.zeros(())
    pos, vel, acc = track_reference(amp, omega, phase, t)
    return TrackTaskState(
        target_pos=pos, target_vel=vel, target_acc=acc,
        amp=amp, omega=omega, phase=phase, t=t,
    )


def _step(ts: TrackTaskState, params: EnvParams) -> TrackTaskState:
    t = ts.t + params.dt
    pos, vel, acc = track_reference(ts.amp, ts.omega, ts.phase, t)
    return ts.replace(target_pos=pos, target_vel=vel, target_acc=acc, t=t)


def _obs(ts: TrackTaskState, x: Array) -> Array:
    del x
    return ts.target_acc / 10.0  # static scale, alpha-independent (D20)


TRACK = Task(name="track", reset=_reset, step=_step, obs=_obs, obs_dim=3)
