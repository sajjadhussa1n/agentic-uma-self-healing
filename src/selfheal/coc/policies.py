"""Compensation policies behind one interface: ``policy.act(scope) -> action``.

The four policies form the ablation ladder that the results table reports:

===============  ==========================================================
do-nothing       let the neighbours absorb the victims by plain reselection
random           uniform actions -- the "is the action space even useful?" control
prior            physics prior alone, deterministic, no learning
residual         prior + a bounded PPO correction (the proposed method)
===============  ==========================================================

Reporting the ladder rather than just "ours vs do-nothing" is deliberate: it is
the only way to show that the learned part earns its keep on top of the physics,
which is exactly the question a reviewer (or an interviewer) asks first.

Stable-Baselines3 is imported lazily, so the whole pipeline -- build, detect,
prior-based compensation, plots and animation -- runs with no deep-learning
dependency installed at all.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .observation import augment_with_prior, base_observation
from .prior import physics_prior_action

__all__ = ["CompensationPolicy", "DoNothingPolicy", "RandomPolicy", "PhysicsPriorPolicy",
           "ResidualPolicy", "build_policy", "POLICY_NAMES"]

POLICY_NAMES = ("donothing", "random", "prior", "residual")


class CompensationPolicy:
    """Base class. ``act`` returns a normalised action in [-1, 1]^(2N)."""

    name = "base"
    label = "Base"

    def reset(self, scope) -> None:
        """Hook called once per episode, before the first action."""

    def act(self, scope) -> np.ndarray:
        raise NotImplementedError


class DoNothingPolicy(CompensationPolicy):
    """No actuator changes: pure reselection onto surviving neighbours."""

    name, label = "donothing", "Do-nothing"

    def act(self, scope) -> np.ndarray:
        return np.zeros(scope.action_dim, dtype=np.float32)


class RandomPolicy(CompensationPolicy):
    """Uniform random actions -- a control, not a baseline anyone would deploy."""

    name, label = "random", "Random"

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def act(self, scope) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=scope.action_dim).astype(np.float32)


class PhysicsPriorPolicy(CompensationPolicy):
    """The model-based prior alone."""

    name, label = "prior", "Physics prior"

    def act(self, scope) -> np.ndarray:
        action = physics_prior_action(scope)
        scope.current_prior = action
        return action


class ResidualPolicy(CompensationPolicy):
    """Physics prior + a bounded learned correction (the proposed method).

    ``action = clip(prior + alpha * pi(obs), -1, 1)``, identical to the
    combination used during training -- the shared
    :mod:`~selfheal.coc.observation` and :mod:`~selfheal.coc.prior` modules are
    what guarantee that, rather than a comment asking you to trust it.
    """

    name, label = "residual", "Prior + residual RL"

    def __init__(self, model, alpha: float = 0.3):
        self.model = model
        self.alpha = alpha

    @classmethod
    def from_checkpoint(cls, path: str, alpha: float = 0.3) -> "ResidualPolicy":
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "stable-baselines3 is required for the residual policy. "
                "Install it with `pip install stable-baselines3`, or run the "
                "pipeline with --policy prior."
            ) from exc
        return cls(PPO.load(path, device="cpu"), alpha=alpha)

    def act(self, scope) -> np.ndarray:
        scope.current_prior = physics_prior_action(scope)
        obs = augment_with_prior(scope, base_observation(scope))
        residual, _ = self.model.predict(obs, deterministic=True)
        combined = np.asarray(scope.current_prior, dtype=np.float32) \
            + self.alpha * np.asarray(residual, dtype=np.float32)
        return np.clip(combined, -1.0, 1.0).astype(np.float32)


def build_policy(name: str, model_path: Optional[str] = None, alpha: float = 0.3,
                 seed: Optional[int] = None) -> CompensationPolicy:
    """Factory used by the CLI: ``build_policy("residual", "models/ppo.zip")``."""
    name = name.lower()
    if name == "donothing":
        return DoNothingPolicy()
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "prior":
        return PhysicsPriorPolicy()
    if name == "residual":
        if not model_path:
            raise ValueError("policy='residual' needs --model pointing at a PPO checkpoint.")
        return ResidualPolicy.from_checkpoint(model_path, alpha=alpha)
    raise ValueError(f"Unknown policy '{name}'. Choose from {POLICY_NAMES}.")
