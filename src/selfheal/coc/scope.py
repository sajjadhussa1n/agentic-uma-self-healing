"""``OutageScope`` -- one outage plus the neighbours allowed to compensate for it.

This is the central abstraction of the compensation layer, and the main
structural change from the original notebook. There, the Gym environment owned
the observation, the prior and the action application, and multi-outage
deployment had to *duck-type* a fake environment and call the env's methods
unbound to reuse them. Here the reusable part is a first-class object:

* :class:`~selfheal.coc.env.UmaSelfHealingEnv` **wraps** a scope (training).
* :class:`~selfheal.coc.controller.OutageController` **drives** a scope (deployment).
* Multi-outage is simply *K* independent scopes over one shared network.

So the policy sees exactly the same observation and action semantics at training
time and at inference time, by construction rather than by discipline.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ..config import COCConfig
from ..kpi.impact import compute_outage_impact_report, victim_indices

__all__ = ["OutageScope", "find_nearest_neighbor_sites"]


def find_nearest_neighbor_sites(network, failed_sector_id: int, n_sites: int = 6,
                                active_only: bool = True) -> List[int]:
    """Sector ids of the ``n_sites`` nearest *other* sites to the failed one.

    ``active_only`` excludes sites that are themselves down -- necessary as soon
    as several outages coexist, so a controller is never handed a dead sector as
    a compensation resource.
    """
    fx, fy = network.sectors[failed_sector_id]["bx"], network.sectors[failed_sector_id]["by"]

    site_alive = {}
    for s in network.sectors:
        key = (s["bx"], s["by"])
        site_alive[key] = site_alive.get(key, True) and s["active"]

    coords = [c for c in network.site_coords if c != (fx, fy)]
    if active_only:
        coords = [c for c in coords if site_alive.get(c, False)]
    coords.sort(key=lambda c: np.hypot(c[0] - fx, c[1] - fy))
    nearest = set(coords[:n_sites])
    return [i for i, s in enumerate(network.sectors) if (s["bx"], s["by"]) in nearest]


class OutageScope:
    """Mutable state of one compensation episode against one failure."""

    def __init__(self, network, failed_ids: Sequence[int], neighbor_ids: Sequence[int],
                 before_ues, cfg: Optional[COCConfig] = None):
        self.cfg = cfg or COCConfig()
        self.network = network
        self.failed_ids = list(failed_ids)
        self.neighbor_ids = list(neighbor_ids)
        self.before_ues = before_ues

        self.step_count = 0
        self.victim_idx = victim_indices(before_ues, self.failed_ids)
        self.baseline_report = self.evaluate()
        self.prev_report = self.baseline_report
        self.current_prior = np.zeros(self.action_dim, dtype=np.float32)

    # ------------------------------------------------------------- geometry
    @property
    def n_neighbor_sectors(self) -> int:
        return len(self.neighbor_ids)

    @property
    def action_dim(self) -> int:
        """Two continuous actuators (tilt, power) per controllable sector."""
        return self.n_neighbor_sectors * 2

    @property
    def max_tilt_delta(self) -> float:
        return self.cfg.max_tilt_delta

    @property
    def max_power_delta_db(self) -> float:
        return self.cfg.max_power_delta_db

    @property
    def max_steps(self) -> int:
        return self.cfg.max_steps

    @property
    def nominal_capacity_ue(self) -> int:
        return self.cfg.nominal_capacity_ue

    def failure_centroid(self):
        fx = np.mean([self.network.sectors[i]["bx"] for i in self.failed_ids])
        fy = np.mean([self.network.sectors[i]["by"] for i in self.failed_ids])
        return float(fx), float(fy)

    def victim_positions(self):
        return [(self.before_ues[i]["x"], self.before_ues[i]["y"]) for i in self.victim_idx]

    def unresolved_victims(self, ue_records=None) -> List[int]:
        """Victims still below the coverage threshold in the current state."""
        ues = self.network.compute_kpis() if ue_records is None else ue_records
        th = self.cfg.coverage_threshold_db
        return [i for i in self.victim_idx
                if not (np.isfinite(ues[i]["sinr_db"]) and ues[i]["sinr_db"] >= th)]

    def mean_sinr_of(self, indices, ue_records=None) -> float:
        ues = self.network.compute_kpis() if ue_records is None else ue_records
        if not indices:
            return 0.0
        return float(np.mean([ues[i]["sinr_db"] if np.isfinite(ues[i]["sinr_db"]) else -30.0
                              for i in indices]))

    # ------------------------------------------------------------ evaluation
    def evaluate(self):
        """Recompute the impact report from the network's current state."""
        after_ues = self.network.compute_kpis()
        return compute_outage_impact_report(
            self.network, self.before_ues, after_ues, self.failed_ids,
            coverage_threshold_db=self.cfg.coverage_threshold_db,
            nominal_capacity_ue=self.cfg.nominal_capacity_ue)

    @property
    def solved(self) -> bool:
        return self.prev_report.victim_outage_rate_pct < self.cfg.solved_victim_outage_pct

    @property
    def exhausted(self) -> bool:
        return self.step_count >= self.cfg.max_steps

    # ---------------------------------------------------------------- action
    def apply_action(self, action):
        """Scale a normalised action to physical deltas and commit it.

        ``action`` is in [-1, 1]^(2N): per controllable sector, a tilt delta and
        a power delta. Hardware quantisation happens inside the network.
        """
        action = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
        applied = []
        for idx, sector_id in enumerate(self.neighbor_ids):
            q_tilt, q_power = self.network.apply_compensation(
                sector_id,
                action[idx * 2] * self.cfg.max_tilt_delta,
                action[idx * 2 + 1] * self.cfg.max_power_delta_db)
            applied.append((sector_id, q_tilt, q_power))

        self.prev_report = self.evaluate()
        self.step_count += 1
        return self.prev_report, applied
