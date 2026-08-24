"""In-tree RL algorithms (DECISIONS.md D1: vendored, auditable, citable)."""

from .ppo import ActorCritic, PPOConfig, compute_gae, evaluate, make_train

__all__ = ["ActorCritic", "PPOConfig", "compute_gae", "evaluate", "make_train"]
