"""The environment core: reset, step, autoreset, termination.

Gymnax-style functional interface. All methods are pure; the ``QuadEnv``
instance itself holds only static configuration (the task) and is meant to be
closed over by ``jit``, with ``EnvParams`` passed as a pytree argument.

Batching is external: ``reset``/``step`` operate on a single environment and
are ``vmap``ped by the caller, e.g.::

    env = QuadEnv(HOVER)
    params = default_env_params(alpha=0.5)
    obs, state = jax.vmap(env.reset, (0, None))(keys, params)
    obs, state, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
        keys, state, actions, params)

Semantics that the rest of the stack relies on:

* **Termination vs truncation are distinct** (DECISIONS.md D13). ``info``
  carries both flags exclusively (a step that hits the horizon while also
  violating a bound reports ``terminated``), and ``info["final_obs"]`` is the
  observation of the *pre-reset* state so a learner can bootstrap the value
  of a truncated episode. GAE must bootstrap on truncation and must not on
  termination; ``info["discount"]`` encodes exactly that.
* **Autoreset**: when an episode ends, the returned observation and state are
  those of a freshly reset environment (drawn from the ``key`` passed to
  ``step`` -- callers must supply a fresh key each step). The finished
  episode's terminal observation is only available via ``final_obs``.
* **Non-finite guard**: a non-finite state terminates, its reward is replaced
  by the crash penalty, and autoreset replaces the state -- one bad
  environment cannot poison a batch.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from ..dynamics import actuators, quaternion as quat
from ..dynamics.integrate import rk4
from ..dynamics.params import hover_omega
from ..dynamics.rigidbody import P, Q, V, WB, WR, f17
from .obs import BASE_OBS_DIM, observe
from .rewards import reward_total
from .types import EnvParams, EnvState, Task

__all__ = ["QuadEnv"]


class QuadEnv:
    """Quadrotor environment over a :class:`Task`. Static; see module docs."""

    action_dim: int = 4

    def __init__(self, task: Task):
        self.task = task

    @property
    def obs_dim(self) -> int:
        return BASE_OBS_DIM + self.task.obs_dim

    # ------------------------------------------------------------------ reset

    def reset(self, key: Array, params: EnvParams) -> tuple[Array, EnvState]:
        k_task, k_pos, k_vel, k_axis, k_ang, k_yaw, k_rate, k_rot = (
            jax.random.split(key, 8)
        )
        init = params.init
        task_state = self.task.reset(k_task, params)

        # Position: Gaussian about the target, norm-clipped safely inside the
        # termination sphere so no episode is born dead.
        dp = jax.random.normal(k_pos, (3,)) * init.pos_scale
        n = jnp.linalg.norm(dp)
        dp = dp * jnp.minimum(1.0, 0.8 * params.term.pos / jnp.maximum(n, 1e-9))
        p = self.task.vehicle_center(task_state) + dp

        v = jax.random.normal(k_vel, (3,)) * init.vel_scale

        # Attitude: tilt bounded by max_tilt (rotation about a random axis by
        # an angle below it bounds body-z tilt by that angle), yaw uniform.
        # Not uniform on SO(3) -- see InitBounds.
        axis = jax.random.normal(k_axis, (3,))
        axis = axis / jnp.maximum(jnp.linalg.norm(axis), 1e-9)
        ang = jax.random.uniform(k_ang, (), minval=0.0, maxval=init.max_tilt)
        q_tilt = jnp.concatenate([axis * jnp.sin(ang / 2), jnp.cos(ang / 2)[None]])
        yaw = jax.random.uniform(k_yaw, (), minval=-init.max_yaw, maxval=init.max_yaw)
        q_yaw = jnp.array([0.0, 0.0, 0.0, 1.0]).at[2].set(jnp.sin(yaw / 2)).at[3].set(
            jnp.cos(yaw / 2)
        )
        q = quat.normalize(quat.qmult(q_tilt, q_yaw))

        wb = jax.random.normal(k_rate, (3,)) * init.rate_scale

        # Rotors: near hover, clipped into the alpha envelope so the
        # distribution is identical across alpha wherever envelopes overlap.
        w_h = hover_omega(params.body, params.act)
        lo, hi = actuators.omega_limits(params.act)
        wr = jnp.clip(
            w_h + jax.random.normal(k_rot, (4,)) * init.rotor_scale, lo, hi
        )

        x = jnp.concatenate([p, v, q, wb, wr])
        prev_action = actuators.hover_action(w_h, params.act)
        state = EnvState(
            x=x, prev_action=prev_action, t=jnp.zeros((), jnp.int32), task=task_state
        )
        return self._obs(state, params), state

    # ------------------------------------------------------------------- step

    def step(
        self, key: Array, state: EnvState, action: Array, params: EnvParams
    ) -> tuple[Array, EnvState, Array, Array, dict]:
        a = jnp.clip(action, -1.0, 1.0)
        body, act = params.body, params.act

        x_new = rk4(lambda s: f17(s, a, body, act), state.x, params.dt)
        task_new = self.task.step(state.task, params)
        t_new = state.t + 1

        term_fail = self._terminated(x_new, task_new, params)
        success = self.task.success(task_new, x_new, params) & ~term_fail
        term = term_fail | success
        trunc = (t_new >= params.horizon) & ~term

        reward_fn = self.task.reward if self.task.reward is not None else reward_total
        r_raw = reward_fn(
            x_new, a, state.prev_action, task_new, term_fail, success, params
        )
        reward = jnp.where(jnp.isfinite(r_raw), r_raw, -params.reward.crash)

        state_st = EnvState(x=x_new, prev_action=a, t=t_new, task=task_new)
        obs_st = self._obs(state_st, params)

        done = term | trunc
        obs_re, state_re = self.reset(key, params)
        state_out = jax.tree.map(
            lambda r_, s_: jnp.where(done, r_, s_), state_re, state_st
        )
        obs_out = jnp.where(done, obs_re, obs_st)

        # relative speed at the moment of success: the capture-impulse metric
        ev = task_new.target_vel - x_new[V]
        capture_speed = jnp.where(success, jnp.linalg.norm(ev), 0.0)

        info = {
            "terminated": term,
            "truncated": trunc,
            "success": success,
            "capture_speed": capture_speed,
            "final_obs": obs_st,
            "discount": 1.0 - term.astype(obs_st.dtype),
        }
        return obs_out, state_out, reward, done, info

    # -------------------------------------------------------------- internals

    def _obs(self, state: EnvState, params: EnvParams) -> Array:
        base = observe(state.x, state.prev_action, state.task, params)
        extra = self.task.obs(state.task, state.x)
        return jnp.concatenate([base, extra])

    @staticmethod
    def _terminated(x: Array, task_state, params: EnvParams) -> Array:
        """Bounds plus non-finite guard. NaN comparisons are False, so the
        explicit finiteness check is what catches a corrupted state."""
        ep = x[P] - task_state.target_pos
        out = jnp.linalg.norm(ep) > params.term.pos
        out |= quat.q2R(x[Q])[2, 2] < params.term.cos_tilt
        out |= jnp.linalg.norm(x[WB]) > params.term.rate
        out |= ~jnp.isfinite(x).all()
        return out
