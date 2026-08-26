"""In-tree RL algorithms (DECISIONS.md D1: vendored, auditable, citable)."""

from .ppo import ActorCritic, PPOConfig, compute_gae, evaluate, make_train
from .sac import SACConfig, make_train_sac, sac_act
from .td3 import TD3Config, make_train_td3, td3_act

__all__ = [
    "ActorCritic", "PPOConfig", "compute_gae", "evaluate", "make_train",
    "SACConfig", "make_train_sac", "sac_act",
    "TD3Config", "make_train_td3", "td3_act",
]
