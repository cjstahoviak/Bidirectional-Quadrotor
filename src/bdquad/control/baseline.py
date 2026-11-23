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

from ..algos.ppo import evaluate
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
    **kwargs,
):
    """Deterministic closed-loop evaluation of the baseline on ``env``.

    This *is* :func:`bdquad.algos.ppo.evaluate`, driven from the physical
    state rather than the observation, so the classical row reports exactly
    the metrics the learned rows do (including rotor-envelope usage) and the
    two can never drift apart. The controller follows the task's target
    (position, velocity, and acceleration feedforward where the task state
    carries it), so it is a classical row for track and intercept as well as
    hover. Extra keyword arguments pass straight through.
    """
    gains = BASELINE_GAINS if gains is None else gains
    body, act = env_params.body, env_params.act

    def act_fn(state):
        # follow the task's target with full feedforward where the task
        # provides it (track carries target_acc; hover/intercept do not)
        ts = state.task
        acc = getattr(ts, "target_acc", None)
        ref = Reference(
            pos=ts.target_pos, vel=ts.target_vel,
            acc=acc if acc is not None else jnp.zeros_like(ts.target_pos),
        )
        return classical_action(state.x, body, act, gains, ref)

    return evaluate(
        env, env_params, None, None, key, num_envs=num_envs,
        state_act_fn=act_fn, **kwargs,
    )
