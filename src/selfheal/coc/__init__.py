"""COC -- Cell Outage Compensation: scope, prior, policies, controller, RL envs."""

from .controller import MultiOutageController, OutageController, StepRecord
from .observation import augment_with_prior, base_observation, observation_dim
from .policies import (
    POLICY_NAMES,
    CompensationPolicy,
    DoNothingPolicy,
    PhysicsPriorPolicy,
    RandomPolicy,
    ResidualPolicy,
    build_policy,
)
from .prior import physics_prior_action
from .reward import compute_reward, potential
from .scope import OutageScope, find_nearest_neighbor_sites

__all__ = [
    "OutageScope",
    "find_nearest_neighbor_sites",
    "physics_prior_action",
    "CompensationPolicy",
    "DoNothingPolicy",
    "PhysicsPriorPolicy",
    "RandomPolicy",
    "ResidualPolicy",
    "build_policy",
    "POLICY_NAMES",
    "OutageController",
    "MultiOutageController",
    "StepRecord",
    "base_observation",
    "augment_with_prior",
    "observation_dim",
    "compute_reward",
    "potential",
]


def __getattr__(name):
    """Import the Gym environments lazily -- gymnasium is only needed for training."""
    if name in {"UmaSelfHealingEnv", "ResidualUmaSelfHealingEnv"}:
        from . import env as _env
        return getattr(_env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
