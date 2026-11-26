"""Canonical name -> object mapping for experiments.

Sweep specs are pure data (strings and numbers); this module is the single
place they resolve to tasks, algorithms, budgets and environment parameters,
so experiment configs cannot drift from the code they exercise.

The uniform trainer contract returned by :func:`make_algo`::

    train(rng) -> {"policy_params": pytree, "metrics": {ep_return, ep_len,
                   success_frac, n_episodes, ...}}
    act(policy_params, obs) -> deterministic action

which is what the sweep driver and ``evaluate`` consume, regardless of
algorithm family.
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Callable

import jax.numpy as jnp

from ..algos import (
    PPOConfig,
    SACConfig,
    TD3Config,
    make_train,
    make_train_sac,
    make_train_td3,
    sac_act,
    td3_act,
)
from ..dynamics.params import alpha_config
from ..envs import HOVER, INTERCEPT, TRACK, WAYPOINTS, QuadEnv, task_env_params

__all__ = ["TASKS", "ALGOS", "default_timesteps", "make_env",
           "make_env_params", "make_algo", "matched_authority_omega_max",
           "apply_variant", "demand_of", "upset_of", "impulse_of",
           "UPSET_LEVELS", "IMPULSE_RATE_PER_DV"]

TASKS = {"hover": HOVER, "track": TRACK, "intercept": INTERCEPT,
         "waypoints": WAYPOINTS}
ALGOS = ("ppo", "sac", "td3")

#: Budgets that reached the phase 3/5 gates (PPO) or a competent policy
#: (SAC/TD3 on hover; the off-policy intercept budget is an estimate pending
#: the full grid). Sweep specs scale these rather than restating them.
_DEFAULT_TIMESTEPS = {
    ("hover", "ppo"): 30_000_000,
    ("track", "ppo"): 30_000_000,
    ("intercept", "ppo"): 75_000_000,
    ("hover", "sac"): 2_000_000,
    ("track", "sac"): 4_000_000,
    ("intercept", "sac"): 8_000_000,
    ("hover", "td3"): 2_000_000,
    ("track", "td3"): 4_000_000,
    ("intercept", "td3"): 8_000_000,
    # waypoints (D36): captures give a per-episode signal far denser than
    # intercept's one; 30M to start, revisit if the curves still rise
    ("waypoints", "ppo"): 30_000_000,
    ("waypoints", "sac"): 8_000_000,
    ("waypoints", "td3"): 8_000_000,
}


def default_timesteps(task: str, algo: str) -> int:
    return _DEFAULT_TIMESTEPS[(task, algo)]


def make_env(task: str) -> QuadEnv:
    return QuadEnv(TASKS[task])


def matched_authority_omega_max(alpha: float, base_act) -> float:
    """E7: per-rotor thrust ceiling scaled so the total envelope span
    ``T_max * (1 + alpha)`` is constant, anchored at the default for
    alpha = 1. Isolates *sign flexibility* from *total force*."""
    t_max_default = float(base_act.ct_fwd) * float(base_act.omega_max) ** 2
    t_max = 2.0 * t_max_default / (1.0 + float(alpha))
    return float(jnp.sqrt(t_max / base_act.ct_fwd))


#: Task variants by name. ``demand{X}g`` is E2's track-demand variant: peak
#: reference acceleration X g on every axis (DESIGN section 7), with the
#: frequency range raised to 3-6 rad/s so amplitudes stay under ~3 m and
#: speeds under ~10 m/s at 3 g (amplitude = a/omega^2, speed = a/omega).
_DEMAND = re.compile(r"demand(\d+(?:\.\d+)?)g")
DEMAND_OMEGA = (3.0, 6.0)


def demand_of(variant: str) -> float | None:
    """Demand level in g for a ``demand{X}g`` variant, else ``None``."""
    m = _DEMAND.fullmatch(variant or "")
    return float(m.group(1)) if m else None


#: ``upset{deg}``: E3's initial-state severity (D37). Tilt is uniform in
#: [0, max_tilt] as everywhere else (InitBounds), so the level is the
#: worst case; body-rate and velocity scatter widen with it. The plain
#: hover cell (57 degrees, 1 rad/s, 0.5 m/s) is the series' reference.
UPSET_LEVELS = {
    "upset120": dict(max_tilt=math.radians(120.0), rate_scale=3.0, vel_scale=2.0),
    "upset180": dict(max_tilt=math.pi, rate_scale=5.0, vel_scale=3.0),
}

#: ``impulse{dv}``: E4's impulse severity (D37), ``dv`` in m/s; the body-rate
#: impulse is ``IMPULSE_RATE_PER_DV * dv`` rad/s, so one number is the axis.
_IMPULSE = re.compile(r"impulse(\d+(?:\.\d+)?)")
IMPULSE_RATE_PER_DV = 2.0


def upset_of(variant: str) -> dict | None:
    return UPSET_LEVELS.get(variant or "")


def impulse_of(variant: str) -> float | None:
    """Velocity impulse [m/s] for an ``impulse{dv}`` variant, else ``None``."""
    m = _IMPULSE.fullmatch(variant or "")
    return float(m.group(1)) if m else None


def apply_variant(p, variant: str):
    if not variant:
        return p
    g = demand_of(variant)
    if g is not None:
        return p.replace(track=p.track.replace(
            a_req=g * abs(float(p.body.gravity)),
            omega_min=DEMAND_OMEGA[0], omega_max=DEMAND_OMEGA[1],
        ))
    upset = upset_of(variant)
    if upset is not None:
        return p.replace(init=p.init.replace(**upset))
    dv = impulse_of(variant)
    if dv is not None:
        return p.replace(impulse=p.impulse.replace(
            dv=dv, domega=IMPULSE_RATE_PER_DV * dv))
    raise ValueError(f"unknown task variant {variant!r}")


def make_env_params(
    task: str,
    alpha: float,
    mechanism: str = "blade",
    matched_authority: bool = False,
    variant: str = "",
):
    p = task_env_params(task, alpha=alpha, mechanism=mechanism)
    if matched_authority:
        # The ceiling changes with alpha; costs and observations keep the
        # default ceiling as their scale so they stay comparable (D40).
        p = p.replace(
            act=p.act.replace(
                omega_max=matched_authority_omega_max(alpha, p.act),
                omega_ref=p.act.omega_max,
            )
        )
    return apply_variant(p, variant)


@dataclasses.dataclass(frozen=True)
class AlgoBundle:
    train: Callable[..., Any]  # train(rng) -> {"policy_params", "metrics"}
    act: Callable[..., Any]  # act(policy_params, obs) -> action
    config: Any


def make_algo(
    algo: str, env, env_params, action_bias, timesteps: int,
    overrides: dict | None = None,
) -> AlgoBundle:
    overrides = dict(overrides or {})
    overrides["total_timesteps"] = timesteps

    if algo == "ppo":
        cfg = dataclasses.replace(PPOConfig(), **overrides)
        train, net = make_train(cfg, env, env_params, action_bias)
        act = lambda p, o: net.apply(p, o)[0]
        key = "params"
    elif algo == "sac":
        cfg = dataclasses.replace(SACConfig(), **overrides)
        train, actor = make_train_sac(cfg, env, env_params, action_bias)
        act = sac_act(actor)
        key = "actor_params"
    elif algo == "td3":
        cfg = dataclasses.replace(TD3Config(), **overrides)
        train, actor = make_train_td3(cfg, env, env_params, action_bias)
        act = td3_act(actor)
        key = "actor_params"
    else:
        raise ValueError(f"unknown algo {algo!r}")

    def train_uniform(rng):
        out = train(rng)
        m = out["metrics"]
        return {
            "policy_params": out[key],
            "metrics": {
                "ep_return": m["ep_return"],
                "ep_len": m["ep_len"],
                "success_frac": m["success_frac"]
                if "success_frac" in m
                else jnp.zeros_like(m["ep_return"]),
                "captures_per_ep": m["captures_per_ep"]
                if "captures_per_ep" in m
                else jnp.zeros_like(m["ep_return"]),
                "n_episodes": m["n_episodes"],
            },
        }

    return AlgoBundle(train=train_uniform, act=act, config=cfg)
