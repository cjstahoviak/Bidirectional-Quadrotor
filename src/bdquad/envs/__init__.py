"""Gymnax-style quadrotor environments."""

from .core import QuadEnv
from .obs import BASE_OBS_DIM, observe
from .rewards import reward_terms, reward_total
from .tasks import HOVER, INTERCEPT, TRACK
from .types import (
    EnvParams,
    EnvState,
    InitBounds,
    InterceptConfig,
    RewardWeights,
    Task,
    TerminationBounds,
    TrackConfig,
    default_env_params,
    task_env_params,
)

__all__ = [
    "QuadEnv", "HOVER", "TRACK", "INTERCEPT", "BASE_OBS_DIM", "observe", "reward_terms",
    "reward_total", "EnvParams", "EnvState", "InitBounds", "RewardWeights",
    "Task", "TerminationBounds", "TrackConfig", "InterceptConfig", "Task", "TerminationBounds", "TrackConfig", "InterceptConfig", "task_env_params",
]
