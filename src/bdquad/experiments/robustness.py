"""E4: eval-only robustness of trained policies (no training).

Three perturbations, applied at evaluation time to policies trained nominal:

* **wind** -- constant inertial wind through the existing drag model
  (``BodyParams.wind``), unseen during training;
* **mass error** -- the vehicle is heavier/lighter than the training model;
* **rotor failure** -- one motor commanded to zero for the whole episode
  (implemented as an action mask, so the rotor spins down through its own
  lag: a motor cut, not a vanished rotor). The surviving rotors' reverse
  authority is the interesting variable -- this case is the study's most
  practical argument for alpha.

Each returns the same metric dict as ``evaluate``, so robustness rows land in
the same tables as everything else. The rotor-failure case reports the mean
over the four single-rotor cuts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..algos.ppo import evaluate

__all__ = ["PERTURBATIONS", "evaluate_perturbed"]


def _wind(env_params, magnitude: float = 2.0):
    return env_params.replace(
        body=env_params.body.replace(
            wind=jnp.array([magnitude, 0.0, 0.0])
        )
    )


def _mass(env_params, factor: float = 1.2):
    return env_params.replace(
        body=env_params.body.replace(mass=env_params.body.mass * factor)
    )


PERTURBATIONS = {
    "nominal": lambda p: p,
    "wind_2ms": _wind,
    "mass_p20": _mass,
    "rotor_out": None,  # handled separately: action mask, not env params
}


def _masked_act(act_fn, rotor: int):
    def act(params, obs):
        a = act_fn(params, obs)
        return a.at[..., rotor].set(0.0)

    return act


def evaluate_perturbed(
    env, env_params, act_fn, policy_params, key, num_envs: int = 128
) -> dict[str, dict]:
    """All perturbations for one trained policy. Returns {name: metrics}.

    Eval keys are derived from each perturbation's fixed position in
    ``PERTURBATIONS``, never from ``hash(name)`` -- Python randomises string
    hashes per process (PYTHONHASHSEED), which would silently change the
    evaluation episodes between runs of the same policy.
    """
    out = {}
    for i, (name, fn) in enumerate(PERTURBATIONS.items()):
        if name == "rotor_out":
            rows = []
            for rotor in range(4):
                rows.append(
                    evaluate(
                        env, env_params, None, policy_params,
                        jax.random.fold_in(key, 40 + rotor),
                        num_envs=num_envs,
                        act_fn=_masked_act(act_fn, rotor),
                    )
                )
            out[name] = {
                k: float(np.mean([r[k] for r in rows])) for k in rows[0]
            }
        else:
            out[name] = evaluate(
                env, fn(env_params), None, policy_params,
                jax.random.fold_in(key, i),
                num_envs=num_envs, act_fn=act_fn,
            )
    return out
