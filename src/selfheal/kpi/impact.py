"""Victim-centric outage impact metrics.

Network-wide coverage percentage is a poor objective for self-healing: a whole
site can go dark in a 57-cell network and move the network average by a couple
of points, because the UEs that lost service are a small fraction of the total.
Everything here is therefore scored on the **victims** -- the UEs that were
attached to the failed sectors *before* the failure -- plus the collateral the
compensation causes on the neighbours that absorb them.

Metrics
-------
victim_outage_rate_pct
    Share of victims still below the coverage threshold. This is the objective.
victim_mean_delta_sinr_db
    Mean SINR the victims lost relative to pre-failure. The shaping signal.
neighbor_overload_index
    Worst absorbing-sector load / nominal capacity. Guards against "solving"
    the outage by dumping every victim onto one neighbour.
jains_fairness_index
    Network-wide load balance, so improvements are not paid for elsewhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

__all__ = [
    "OutageImpactReport",
    "compute_outage_impact_report",
    "format_outage_impact_report",
    "victim_indices",
    "snapshot_association",
]

FLOOR_SINR_DB = -30.0   # stand-in for -inf (no serving cell) in averages


def snapshot_association(ue_records) -> List[Optional[int]]:
    return [u["serving_cell"] for u in ue_records]


def victim_indices(before_ues, failed_sector_ids) -> List[int]:
    """UE indices attached to a failed sector *before* the failure."""
    failed = set(failed_sector_ids)
    return [i for i, u in enumerate(before_ues) if u["serving_cell"] in failed]


@dataclass
class OutageImpactReport:
    """Immutable snapshot of outage impact at one point in an episode.

    Supports ``report["key"]`` as well as ``report.key`` so that dictionaries
    logged by older notebooks/checkpoints keep working unchanged.
    """

    num_victims: int
    victim_outage_rate_pct: float
    victim_mean_sinr_before_db: Optional[float]
    victim_mean_sinr_after_db: Optional[float]
    victim_mean_delta_sinr_db: float
    p5_sinr_before_db: float
    p5_sinr_after_db: float
    network_coverage_before_pct: float
    network_coverage_after_pct: float
    absorbing_sectors: List[int] = field(default_factory=list)
    absorbing_sector_loads: Dict[int, int] = field(default_factory=dict)
    absorbing_sector_load_ratios: Dict[int, float] = field(default_factory=dict)
    neighbor_overload_index: float = 0.0
    jains_fairness_index: float = 1.0

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_outage_impact_report(network, before_ues, after_ues, failed_sector_ids,
                                 coverage_threshold_db: float = 0.0,
                                 nominal_capacity_ue: int = 25) -> OutageImpactReport:
    """Compare pre-failure and current UE snapshots for a given failure set."""
    victim_idx = victim_indices(before_ues, failed_sector_ids)

    victim_sinr_before = [before_ues[i]["sinr_db"] for i in victim_idx]
    victim_sinr_after = [after_ues[i]["sinr_db"] for i in victim_idx]
    victim_outage_rate = (np.mean([s < coverage_threshold_db for s in victim_sinr_after])
                          if victim_idx else 0.0)
    victim_delta_sinr = (np.mean([b - a for b, a in zip(victim_sinr_before, victim_sinr_after)
                                  if np.isfinite(b) and np.isfinite(a)])
                         if victim_idx else 0.0)

    after_sinrs = np.array([u["sinr_db"] if np.isfinite(u["sinr_db"]) else FLOOR_SINR_DB
                            for u in after_ues])
    before_sinrs = np.array([u["sinr_db"] if np.isfinite(u["sinr_db"]) else FLOOR_SINR_DB
                             for u in before_ues])

    active_sectors = [i for i, s in enumerate(network.sectors) if s["active"]]
    loads = {i: 0 for i in active_sectors}
    for u in after_ues:
        if u["serving_cell"] is not None:
            loads[u["serving_cell"]] = loads.get(u["serving_cell"], 0) + 1
    load_ratios = {i: loads[i] / nominal_capacity_ue for i in active_sectors}

    absorbing = sorted({after_ues[i]["serving_cell"] for i in victim_idx
                        if after_ues[i]["serving_cell"] is not None})
    overload = max([load_ratios[s] for s in absorbing], default=0.0)

    load_vec = np.array(list(loads.values()), dtype=float)
    jains = ((load_vec.sum() ** 2) / (len(load_vec) * (load_vec ** 2).sum())
             if load_vec.sum() > 0 else 1.0)

    return OutageImpactReport(
        num_victims=len(victim_idx),
        victim_outage_rate_pct=float(100 * victim_outage_rate),
        victim_mean_sinr_before_db=float(np.mean(victim_sinr_before)) if victim_idx else None,
        victim_mean_sinr_after_db=float(np.mean([s if np.isfinite(s) else FLOOR_SINR_DB
                                                 for s in victim_sinr_after])) if victim_idx else None,
        victim_mean_delta_sinr_db=float(victim_delta_sinr),
        p5_sinr_before_db=float(np.percentile(before_sinrs, 5)),
        p5_sinr_after_db=float(np.percentile(after_sinrs, 5)),
        network_coverage_before_pct=float(100 * np.mean(before_sinrs >= coverage_threshold_db)),
        network_coverage_after_pct=float(100 * np.mean(after_sinrs >= coverage_threshold_db)),
        absorbing_sectors=[int(s) for s in absorbing],
        absorbing_sector_loads={int(s): int(loads[s]) for s in absorbing},
        absorbing_sector_load_ratios={int(s): round(load_ratios[s], 2) for s in absorbing},
        neighbor_overload_index=float(overload),
        jains_fairness_index=float(jains),
    )


def format_outage_impact_report(report: OutageImpactReport) -> str:
    """Human-readable multi-line rendering, used by the CLI and the agent."""
    lines = [f"Victims (UEs on failed sector(s)): {report.num_victims}",
             f"  Victim outage rate:            {report.victim_outage_rate_pct:.1f}%"]
    if report.victim_mean_sinr_before_db is not None:
        lines.append(f"  Victim mean SINR:              "
                     f"{report.victim_mean_sinr_before_db:.1f} dB -> "
                     f"{report.victim_mean_sinr_after_db:.1f} dB "
                     f"(delta = {report.victim_mean_delta_sinr_db:.1f} dB)")
    lines += [
        f"  Network 5th-pct SINR:          {report.p5_sinr_before_db:.1f} dB -> "
        f"{report.p5_sinr_after_db:.1f} dB",
        f"  Network coverage:              {report.network_coverage_before_pct:.1f}% -> "
        f"{report.network_coverage_after_pct:.1f}%",
        f"  Absorbing neighbour sectors:   {report.absorbing_sectors}",
        f"  Load ratios:                   {report.absorbing_sector_load_ratios}",
        f"  Neighbour overload index:      {report.neighbor_overload_index:.2f}",
        f"  Jain's fairness index:         {report.jains_fairness_index:.3f}",
    ]
    return "\n".join(lines)
