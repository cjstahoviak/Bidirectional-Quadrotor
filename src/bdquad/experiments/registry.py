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
from ..envs import HOVER, INTERCEPT, TRACK, QuadEnv, task_env_params

__all__ = ["TASKS", "ALGOS", "default_timesteps", "make_env",
           "make_env_params", "make_algo", "matched_authority_omega_max"]

TASKS = {"hover": HOVER, "track": TRACK, "intercept": INTERCEPT}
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
}


def default_timesteps(task: str, algo: str) -> int:
    return _DEFAULT_TIMESTEPS[(task, algo)]


def make_env(task: str) -> QuadEnv:
    return QuadEnv(TASKS[task])


def matched_authority_omega_max(alpha: float, base_act) -> float:
    """E2: per-rotor thrust ceiling scaled so the total envelope span
    ``T_max * (1 + alpha)`` is constant, anchored at the default for
    alpha = 1. Isolates *sign flexibility* from *total force*."""
    t_max_default = float(base_act.ct_fwd) * float(base_act.omega_max) ** 2
    t_max = 2.0 * t_max_default / (1.0 + float(alpha))
    return float(jnp.sqrt(t_max / base_act.ct_fwd))


def make_env_params(
    task: str,
    alpha: float,
    mechanism: str = "blade",
    matched_authority: bool = False,
):
    p = task_env_params(task, alpha=alpha, mechanism=mechanism)
    if matched_authority:
        p = p.replace(
            act=p.act.replace(
                omega_max=matched_authority_omega_max(alpha, p.act)
            )
        )
    return p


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
                "n_episodes": m["n_episodes"],
            },
        }

    return AlgoBundle(train=train_uniform, act=act, config=cfg)
