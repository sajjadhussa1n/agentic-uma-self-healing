"""Availability-style KPIs, for comparison against the published literature.

Several self-healing papers score coverage/service *availability* against fixed
RSRP and throughput thresholds rather than victim SINR. Reporting both keeps
the results legible to reviewers coming from either convention, and makes the
threshold sensitivity explicit instead of hidden in one arbitrary cut-off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np

__all__ = ["AvailabilityThresholds", "availability_metrics", "LITERATURE_THRESHOLDS",
           "derive_thresholds_from_healthy"]


@dataclass(frozen=True)
class AvailabilityThresholds:
    rsrp_quality_dbm: float
    rsrp_service_dbm: float
    thr_quality_mbps: float
    thr_service_mbps: float


#: Literature-style absolute cut-offs (coverage/service availability).
LITERATURE_THRESHOLDS = AvailabilityThresholds(
    rsrp_quality_dbm=-127.0, rsrp_service_dbm=-127.0,
    thr_quality_mbps=3.0, thr_service_mbps=3.0)

#: Percentile-calibrated cut-offs for *this* deployment: the quality level sits
#: near the healthy 20-30th percentile and the service level near the 1-2nd, so
#: a healthy network scores ~70-80% and ~98-99% respectively.
CALIBRATED_THRESHOLDS = AvailabilityThresholds(
    rsrp_quality_dbm=-56.0, rsrp_service_dbm=-65.0,
    thr_quality_mbps=20.0, thr_service_mbps=10.0)


def availability_metrics(ue_records, thresholds: AvailabilityThresholds,
                         idx_subset: Optional[Iterable[int]] = None) -> Dict[str, float]:
    """Coverage and service availability (%) over all UEs or a victim subset."""
    idxs = list(idx_subset) if idx_subset is not None else list(range(len(ue_records)))
    if not idxs:
        return {"rsrp_quality": 100.0, "rsrp_service": 100.0,
                "thr_quality": 100.0, "thr_service": 100.0}
    rsrp = np.array([ue_records[i]["rx_power_dbm"] if np.isfinite(ue_records[i]["rx_power_dbm"])
                     else -200.0 for i in idxs])
    thr = np.array([ue_records[i]["throughput_mbps"] for i in idxs])
    return {
        "rsrp_quality": float(100 * np.mean(rsrp >= thresholds.rsrp_quality_dbm)),
        "rsrp_service": float(100 * np.mean(rsrp >= thresholds.rsrp_service_dbm)),
        "thr_quality": float(100 * np.mean(thr >= thresholds.thr_quality_mbps)),
        "thr_service": float(100 * np.mean(thr >= thresholds.thr_service_mbps)),
    }


def derive_thresholds_from_healthy(build_fn, n_networks: int = 10,
                                   quality_pct: float = 25.0,
                                   service_pct: float = 2.0) -> AvailabilityThresholds:
    """Pool healthy realisations and read the thresholds off the percentiles.

    ``build_fn(seed) -> UmaNetwork``. Percentile calibration is what keeps the
    availability numbers meaningful across scenarios: an absolute -127 dBm
    cut-off is never crossed in a dense 500 m-ISD UMa layout, so it would report
    100% availability for every method and rank nothing.
    """
    rsrp_all, thr_all = [], []
    for i in range(n_networks):
        net = build_fn(100 + i)
        for u in net.compute_kpis():
            if np.isfinite(u["rx_power_dbm"]):
                rsrp_all.append(u["rx_power_dbm"])
            thr_all.append(u["throughput_mbps"])
    rsrp_all = np.array(rsrp_all)
    thr_all = np.array(thr_all)
    return AvailabilityThresholds(
        rsrp_quality_dbm=float(np.percentile(rsrp_all, quality_pct)),
        rsrp_service_dbm=float(np.percentile(rsrp_all, service_pct)),
        thr_quality_mbps=float(np.percentile(thr_all, quality_pct)),
        thr_service_mbps=float(np.percentile(thr_all, service_pct)),
    )
