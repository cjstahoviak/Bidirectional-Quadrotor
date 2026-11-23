"""Gymnax-style quadrotor environments."""

from .core import QuadEnv
from .obs import BASE_OBS_DIM, observe
from .rewards import reward_terms, reward_total
from .tasks import HOVER, INTERCEPT, TRACK, WAYPOINTS
from .types import (
    EnvParams,
    EnvState,
    ImpulseConfig,
    InitBounds,
    InterceptConfig,
    RewardWeights,
    Task,
    TerminationBounds,
    TrackConfig,
    WaypointsConfig,
    default_env_params,
    task_env_params,
)

__all__ = [
    "QuadEnv", "HOVER", "TRACK", "INTERCEPT", "WAYPOINTS", "BASE_OBS_DIM",
    "observe", "reward_terms", "reward_total", "EnvParams", "EnvState",
    "ImpulseConfig", "InitBounds", "RewardWeights", "Task", "TerminationBounds", "TrackConfig",
    "InterceptConfig", "WaypointsConfig", "default_env_params", "task_env_params",
]
