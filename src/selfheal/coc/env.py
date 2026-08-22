"""Gymnasium environments for training the compensation policy.

``UmaSelfHealingEnv``
    One episode = one injected site outage. The agent proposes tilt and power
    deltas for the sectors of the six nearest sites over at most ``max_steps``.

``ResidualUmaSelfHealingEnv``
    The environment actually used for training. The applied action is
    ``clip(prior + alpha * policy_action, -1, 1)``: the physics prior does the
    coarse work and the policy learns a bounded correction on top. With
    ``alpha = 0.3`` the policy can refine the prior but cannot override it
    wholesale, which keeps early exploration from wandering into the
    "detune every neighbour" region of an 18-sector continuous action space.

Both environments are thin: the network, the scope, the observation, the prior
and the reward all live in their own modules, so the exact same objects are used
at deployment time by :class:`~selfheal.coc.controller.OutageController`.
"""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import COCConfig, NetworkConfig, RewardConfig
from ..network.factory import build_uma_network
from .observation import augment_with_prior, base_observation, observation_dim
from .prior import physics_prior_action
from .reward import compute_reward
from .scope import OutageScope, find_nearest_neighbor_sites

__all__ = ["UmaSelfHealingEnv", "ResidualUmaSelfHealingEnv"]


class UmaSelfHealingEnv(gym.Env):
    """Continuous-action self-healing environment over a fresh network per episode."""

    metadata = {"render_modes": []}

    def __init__(self, num_cells: int = 57, num_ue: int = 500, fc_ghz: float = 3.5,
                 coc_cfg: Optional[COCConfig] = None,
                 reward_cfg: Optional[RewardConfig] = None, seed: Optional[int] = None,
                 **coc_overrides):
        super().__init__()
        self.cfg = coc_cfg or COCConfig(**coc_overrides)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.net_cfg = NetworkConfig(num_cells=num_cells, num_ue=num_ue, fc_ghz=fc_ghz)
        self._seed = seed

        self.n_neighbor_sectors = self.cfg.n_neighbor_sites * 3   # sites are tri-sector
        self.action_space = spaces.Box(low=-1.0, high=1.0,
                                       shape=(self.n_neighbor_sectors * 2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0,
            shape=(observation_dim(self.n_neighbor_sectors, with_prior=self._uses_prior()),),
            dtype=np.float32)

        self.network = None
        self.scope: Optional[OutageScope] = None
        self.failed_sector = None

    # ------------------------------------------------------------- overrides
    @staticmethod
    def _uses_prior() -> bool:
        return False

    def _observe(self) -> np.ndarray:
        return base_observation(self.scope)

    def _to_applied_action(self, action) -> np.ndarray:
        return np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

    # ----------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        net_seed = seed if seed is not None else int(self.np_random.integers(0, 1_000_000))
        self.network = build_uma_network(num_cells=self.net_cfg.num_cells,
                                         num_ue=self.net_cfg.num_ue,
                                         fc_ghz=self.net_cfg.fc_ghz,
                                         seed=net_seed, verbose=False)

        site_coords = self.network.site_coords
        chosen = site_coords[int(self.np_random.integers(0, len(site_coords)))]
        self.failed_sector = next(i for i, s in enumerate(self.network.sectors)
                                  if (s["bx"], s["by"]) == chosen)

        before_ues = self.network.compute_kpis()          # pre-failure snapshot
        failed_ids = self.network.trigger_site_outage(self.failed_sector)
        neighbor_ids = find_nearest_neighbor_sites(self.network, self.failed_sector,
                                                   self.cfg.n_neighbor_sites)
        if len(neighbor_ids) != self.n_neighbor_sectors:
            raise RuntimeError(
                f"Expected {self.n_neighbor_sectors} controllable sectors "
                f"({self.cfg.n_neighbor_sites} tri-sector sites), got {len(neighbor_ids)}.")

        self.scope = OutageScope(self.network, failed_ids, neighbor_ids, before_ues, self.cfg)
        if self._uses_prior():
            self.scope.current_prior = physics_prior_action(self.scope)
        return self._observe(), {"baseline_report": self.scope.baseline_report}

    def step(self, action):
        applied_action = self._to_applied_action(action)
        prev_report = self.scope.prev_report          # capture before the state moves
        report, applied = self.scope.apply_action(applied_action)

        terminated = bool(self.scope.solved)
        truncated = bool(self.scope.exhausted) and not terminated
        reward = compute_reward(report, prev_report, self.scope.baseline_report,
                                applied_action, is_final_step=terminated or truncated,
                                cfg=self.reward_cfg)

        if self._uses_prior() and not (terminated or truncated):
            self.scope.current_prior = physics_prior_action(self.scope)

        info = {"report": report, "applied_actions": applied,
                "prior_action": np.asarray(self.scope.current_prior).copy()}
        return self._observe(), reward, terminated, truncated, info

    def render(self):  # pragma: no cover - interactive helper
        from ..viz.plots import plot_network_state
        plot_network_state(self.network, title=f"Episode state (step {self.scope.step_count})")


class ResidualUmaSelfHealingEnv(UmaSelfHealingEnv):
    """Residual-RL variant: the policy corrects the physics prior."""

    def __init__(self, *args, alpha: float = 0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg.alpha = alpha
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0,
            shape=(observation_dim(self.n_neighbor_sectors, with_prior=True),),
            dtype=np.float32)

    @staticmethod
    def _uses_prior() -> bool:
        return True

    def _observe(self) -> np.ndarray:
        return augment_with_prior(self.scope, base_observation(self.scope))

    def _to_applied_action(self, action) -> np.ndarray:
        combined = np.asarray(self.scope.current_prior, dtype=np.float32) \
            + self.cfg.alpha * np.asarray(action, dtype=np.float32)
        return np.clip(combined, -1.0, 1.0)
