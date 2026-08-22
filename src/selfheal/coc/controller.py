"""Deployment-time execution of a compensation policy.

``OutageController`` drives one :class:`~selfheal.coc.scope.OutageScope` with a
policy, exactly the way the Gym environment does during training, but against a
network that already exists rather than one created per episode.

``MultiOutageController`` handles *K* simultaneous failures by giving each one
its own controller with its own neighbour scope, its own prior and its own
policy call, and **no coordination between them**. That is the interesting
stress test rather than a limitation: a policy trained on isolated single
outages is being asked to degrade gracefully when two rescue attempts contend
for the same neighbour sectors. The controller reports how many sectors are
contested so the degradation can be attributed rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..config import COCConfig
from .policies import CompensationPolicy
from .scope import OutageScope, find_nearest_neighbor_sites

__all__ = ["StepRecord", "OutageController", "MultiOutageController"]


@dataclass
class StepRecord:
    """One compensation step, for plotting, animation and audit."""

    step: int
    victim_outage_rate_pct: float
    victim_mean_sinr_after_db: Optional[float]
    neighbor_overload_index: float
    jains_fairness_index: float
    network_coverage_pct: float
    applied_actions: List = field(default_factory=list)

    @classmethod
    def from_report(cls, step: int, report, applied) -> "StepRecord":
        return cls(step=step,
                   victim_outage_rate_pct=report.victim_outage_rate_pct,
                   victim_mean_sinr_after_db=report.victim_mean_sinr_after_db,
                   neighbor_overload_index=report.neighbor_overload_index,
                   jains_fairness_index=report.jains_fairness_index,
                   network_coverage_pct=report.network_coverage_after_pct,
                   applied_actions=[(int(s), float(t), float(p)) for s, t, p in applied])

    def summary(self) -> str:
        moved = sum(1 for _s, t, p in self.applied_actions if abs(t) > 1e-9 or abs(p) > 1e-9)
        return (f"step {self.step:>2}: victim outage {self.victim_outage_rate_pct:5.1f}%  "
                f"overload {self.neighbor_overload_index:4.2f}  "
                f"fairness {self.jains_fairness_index:5.3f}  "
                f"sectors moved {moved:>2}")


class OutageController:
    """Runs a policy against one outage until solved or out of steps."""

    def __init__(self, scope: OutageScope, policy: CompensationPolicy):
        self.scope = scope
        self.policy = policy
        self.history: List[StepRecord] = []
        self.policy.reset(scope)

    # ---------------------------------------------------------------- factory
    @classmethod
    def for_failed_site(cls, network, failed_site_sector: int, before_ues,
                        policy: CompensationPolicy, cfg: Optional[COCConfig] = None,
                        failed_ids: Optional[Sequence[int]] = None) -> "OutageController":
        """Build a controller for the site containing ``failed_site_sector``.

        ``failed_ids`` may be passed explicitly when only part of a site is down
        -- inferring "the whole site failed" from one sector id is wrong as soon
        as single-sector faults are in scope.
        """
        cfg = cfg or COCConfig()
        if failed_ids is None:
            site = (network.sectors[failed_site_sector]["bx"],
                    network.sectors[failed_site_sector]["by"])
            failed_ids = [i for i, s in enumerate(network.sectors)
                          if (s["bx"], s["by"]) == site and not s["active"]]
        neighbor_ids = find_nearest_neighbor_sites(network, failed_site_sector,
                                                   cfg.n_neighbor_sites, active_only=True)
        scope = OutageScope(network, failed_ids, neighbor_ids, before_ues, cfg)
        return cls(scope, policy)

    # ------------------------------------------------------------------- run
    @property
    def done(self) -> bool:
        return self.scope.solved or self.scope.exhausted

    def step(self) -> StepRecord:
        """One closed-loop iteration: observe -> act -> apply -> re-evaluate."""
        action = self.policy.act(self.scope)
        report, applied = self.scope.apply_action(action)
        record = StepRecord.from_report(self.scope.step_count, report, applied)
        self.history.append(record)
        return record

    def run(self, on_step: Optional[Callable[[StepRecord], None]] = None) -> List[StepRecord]:
        """Iterate until the outage is compensated or the step budget is spent."""
        while not self.done:
            record = self.step()
            if on_step is not None:
                on_step(record)
        return self.history

    # --------------------------------------------------------------- results
    def summary(self) -> Dict[str, float]:
        base, final = self.scope.baseline_report, self.scope.prev_report
        return {
            "failed_sectors": list(self.scope.failed_ids),
            "controllable_sectors": len(self.scope.neighbor_ids),
            "num_victims": base.num_victims,
            "victim_outage_before_pct": base.victim_outage_rate_pct,
            "victim_outage_after_pct": final.victim_outage_rate_pct,
            "improvement_pp": base.victim_outage_rate_pct - final.victim_outage_rate_pct,
            "victim_sinr_before_db": base.victim_mean_sinr_after_db,
            "victim_sinr_after_db": final.victim_mean_sinr_after_db,
            "overload_before": base.neighbor_overload_index,
            "overload_after": final.neighbor_overload_index,
            "fairness_before": base.jains_fairness_index,
            "fairness_after": final.jains_fairness_index,
            "steps_used": self.scope.step_count,
            "solved": bool(self.scope.solved),
        }


class MultiOutageController:
    """K simultaneous outages, one independent controller each, no coordination."""

    def __init__(self, network, failed_site_sectors: Sequence[int], before_ues,
                 policy_factory: Callable[[], CompensationPolicy],
                 cfg: Optional[COCConfig] = None):
        self.network = network
        self.cfg = cfg or COCConfig()
        self.controllers = [
            OutageController.for_failed_site(network, rep, before_ues, policy_factory(), self.cfg)
            for rep in failed_site_sectors
        ]

    @property
    def contested_sectors(self) -> List[int]:
        """Sectors that more than one controller believes it owns."""
        contested = set()
        sets = [set(c.scope.neighbor_ids) for c in self.controllers]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                contested |= sets[i] & sets[j]
        return sorted(contested)

    def run(self, on_step: Optional[Callable[[int, List[StepRecord]], None]] = None):
        """Round-robin the controllers so their actions interleave step by step."""
        for step in range(self.cfg.max_steps):
            records = [c.step() for c in self.controllers if not c.done]
            if not records:
                break
            if on_step is not None:
                on_step(step + 1, records)
        return [c.history for c in self.controllers]

    def summary(self) -> Dict[str, float]:
        per_outage = [c.summary() for c in self.controllers]
        loads = self.network.cell_loads()
        active = [i for i, s in enumerate(self.network.sectors) if s["active"]]
        ratios = [loads[i] / self.cfg.nominal_capacity_ue for i in active]
        load_vec = np.array([loads[i] for i in active], dtype=float)
        fairness = ((load_vec.sum() ** 2) / (len(load_vec) * (load_vec ** 2).sum())
                    if load_vec.sum() > 0 else 1.0)
        return {
            "k_outages": len(self.controllers),
            "n_contested_sectors": len(self.contested_sectors),
            "mean_victim_outage_before_pct": float(np.mean(
                [p["victim_outage_before_pct"] for p in per_outage])),
            "mean_victim_outage_after_pct": float(np.mean(
                [p["victim_outage_after_pct"] for p in per_outage])),
            "network_overload": float(max(ratios) if ratios else 0.0),
            "network_fairness": float(fairness),
            "per_outage": per_outage,
        }
