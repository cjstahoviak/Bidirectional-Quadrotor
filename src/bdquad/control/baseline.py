"""The classical baseline: geometric controller + constrained allocation,
driving the same 17-state study environment the RL policies fly.

Pipeline per step::

    x (17)  ->  wrench desired by the geometric controller (on the 13-state part)
            ->  per-rotor thrusts via the prioritised allocator (alpha envelope)
            ->  steady-state rotor rates via the signed thrust inverse
            ->  normalised action

The baseline experiences exactly the same actuator physics as the policies --
motor lag, alpha envelope, reversal-through-zero -- and no lag compensation is
added: the controller is the published geometric law, faithfully. Whatever
that costs it under a 30 ms rotor lag is part of the honest comparison and is
reported, not patched away.

``evaluate_classical`` mirrors ``algos.ppo.evaluate`` (same masking, same
metric keys) so baseline rows and policy rows of the results table come from
the same measurement code path shape.

**Baseline gains.** The published gains (``ControllerGains()``: kr=200, kw=15)
were tuned for direct-thrust dynamics and are kept verbatim for the port gate.
Through the 30 ms rotor lag they sit near a stability boundary: at alpha = 0,
where the attitude loop also rides the thrust-box floor, they limit-cycle into
a flip on ~11% of the init distribution (tilt termination at ~115-120 deg
within 0.8 s, from inits as mild as 17 deg -- measured, and *less* tilted
inits crashed no less often, ruling out physical unrecoverability).
``BASELINE_GAINS`` (kr=100, kw=12) was selected by grid search for best
worst-case across alpha in {0, 0.5, 1}: it settles identically (~0 error) and
cuts alpha = 0 crashes to ~2%. One gain set is used at every alpha -- retuning
per alpha would confound the axis the study measures. The residual alpha = 0
crash rate under a well-tuned classical controller is a finding, not a bug.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from ..dynamics.actuators import action_from_omega, omega_from_thrust
from ..dynamics.params import ActuatorParams, BodyParams
from ..dynamics.rigidbody import N_STATE_RIGID
from ..envs.types import EnvParams
from .allocation import allocate
from .geometric import ControllerGains, Reference, wrench

__all__ = ["BASELINE_GAINS", "classical_action", "evaluate_classical"]

#: Retuned for the 30 ms rotor lag; see module docstring. Shared across alpha.
BASELINE_GAINS = ControllerGains(kr=100.0, kw=12.0)


def classical_action(
    x: Array,
    body: BodyParams,
    act: ActuatorParams,
    gains: ControllerGains | None = None,
    ref: Reference | None = None,
) -> Array:
    """Normalised action in ``[-1, 1]^4`` from the full 17-state. Batched.

    ``gains`` defaults to :data:`BASELINE_GAINS`, not the published reference
    gains -- see the module docstring.
    """
    gains = BASELINE_GAINS if gains is None else gains
    w = wrench(x[..., :N_STATE_RIGID], body, gains, ref)
    thrusts = allocate(w, body, act)
    return action_from_omega(omega_from_thrust(thrusts, act), act)


def evaluate_classical(
    env,
    env_params: EnvParams,
    key: Array,
    gains: ControllerGains | None = None,
    num_envs: int = 128,
):
    """Deterministic closed-loop evaluation of the baseline on ``env``.

    Same protocol as ``algos.ppo.evaluate``: episodes masked after their
    first done, settled error over the last tenth of the horizon.
    """
    gains = BASELINE_GAINS if gains is None else gains
    horizon = int(env_params.horizon)
    body, act = env_params.body, env_params.act

    @jax.jit
    def _run(key):
        k_reset, k_run = jax.random.split(key)
        _, state = jax.vmap(env.reset, (0, None))(
            jax.random.split(k_reset, num_envs), env_params
        )

        def step(carry, _):
            key, state, ret, length, alive, crashed = carry
            key, k = jax.random.split(key)
            a = classical_action(state.x, body, act, gains)
            _, state, r, done, info = jax.vmap(env.step, (0, 0, 0, None))(
                jax.random.split(k, num_envs), state, a, env_params
            )
            ret = ret + r * alive
            length = length + alive
            crashed = crashed | (info["terminated"] & (alive > 0.5))
            pos_err = (
                jnp.linalg.norm(info["final_obs"][:, :3], axis=-1)
                * env_params.term.pos
            )
            out = (pos_err, alive)
            alive = alive * (1.0 - done)
            return (key, state, ret, length, alive, crashed), out

        init = (
            k_run, state, jnp.zeros(num_envs), jnp.zeros(num_envs),
            jnp.ones(num_envs), jnp.zeros(num_envs, bool),
        )
        (_, _, ret, length, _, crashed), (pos_err, alive) = jax.lax.scan(
            step, init, None, length=horizon
        )
        return ret, length, crashed, pos_err, alive

    ret, length, crashed, pos_err, alive = _run(key)
    tail = slice(int(0.9 * horizon), None)
    settled = (pos_err[tail] * alive[tail]).sum() / jnp.maximum(
        alive[tail].sum(), 1.0
    )
    return {
        "return_mean": float(ret.mean()),
        "return_iqm": float(
            jnp.mean(jnp.sort(ret)[num_envs // 4 : (3 * num_envs) // 4])
        ),
        "ep_len_mean": float(length.mean()),
        "crash_frac": float(crashed.mean()),
        "settled_pos_err": float(jnp.where(jnp.any(~crashed), settled, jnp.nan)),
    }
