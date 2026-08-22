"""Coverage Outage Detection (COD) from operator-observable signals only.

The one rule this module enforces: **the detector never reads
``sector["active"]``**. A detector that inspects the ground-truth fault flag is
circular -- it reports what it was told, and any downstream compensation result
it feeds is unfalsifiable. Everything here is derived from two quantities a real
OSS already has:

``load``
    Attached-UE count per cell, i.e. a PM counter. A sleeping cell's counter
    collapses because its UEs reselect to neighbours.
``neighbor_rsrp``
    Median RSRP over a fixed set of probe points per sector -- the modelling
    stand-in for MDT / MR measurement reports.

Probe points are generated **once** with their LOS state and shadow-fading
realisation frozen, so a later measurement differs from the baseline only if
transmit power, tilt or the active flag actually changed. Without that freeze
the detector would be comparing two independent noise draws and the thresholds
would be meaningless.

Detection is dual-criterion (RSRP drop **or** load collapse). Either alone has a
failure mode: a lightly loaded rural sector can lose most of its UEs to normal
mobility, and a sector whose neighbours re-tilt toward it sees an RSRP shift
without failing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..config import UE_HEIGHT_M, UMA_SHADOW_FADING, CODConfig
from ..network.link import nearest_wrapped_site, sector_rx_power_dbm
from ..physics.pathloss import uma_los_probability

__all__ = ["CODBaseline", "CODResult", "OutageDetector", "SectorEvidence"]


@dataclass
class SectorEvidence:
    """Per-sector detection evidence -- both criteria, always both reported."""

    sector_id: int
    load_ratio: float
    rsrp_drop_db: float
    load_flag: bool
    rsrp_flag: bool

    @property
    def flagged(self) -> bool:
        return self.load_flag or self.rsrp_flag

    def reason(self) -> str:
        parts = []
        if self.rsrp_flag:
            drop = "inf (fully down)" if not np.isfinite(self.rsrp_drop_db) \
                else f"{self.rsrp_drop_db:.1f} dB"
            parts.append(f"RSRP drop={drop}")
        if self.load_flag:
            parts.append(f"load_ratio={self.load_ratio:.2f}")
        return ", ".join(parts) if parts else "nominal"


@dataclass
class CODResult:
    """Outcome of one detection sweep."""

    evidence: Dict[int, SectorEvidence]
    suspected_sectors: List[int] = field(default_factory=list)

    def describe(self) -> str:
        if not self.suspected_sectors:
            return "No outage detected -- all sectors within calibrated normal range."
        details = "; ".join(f"sector {i} ({self.evidence[i].reason()})"
                            for i in self.suspected_sectors)
        return (f"Suspected outage at {len(self.suspected_sectors)} sector(s): {details}. "
                f"(Detected from PM counters and probe measurements -- "
                f"no internal fault state was inspected.)")

    def score_against(self, true_failed_ids) -> Dict[str, float]:
        """Confusion-matrix scoring against ground truth, for offline evaluation."""
        truth = set(int(i) for i in true_failed_ids)
        pred = set(int(i) for i in self.suspected_sectors)
        tp, fp, fn = len(truth & pred), len(pred - truth), len(truth - pred)
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return {"true_positives": tp, "false_positives": fp, "false_negatives": fn,
                "precision": precision, "recall": recall, "f1": f1}


@dataclass
class CODBaseline:
    """Healthy-network reference: frozen probes plus their measurements."""

    probes: Dict[int, List[dict]]
    load: Dict[int, int]
    neighbor_rsrp: Dict[int, float]


class OutageDetector:
    """Threshold-based COD with a calibrated healthy baseline."""

    def __init__(self, cfg: Optional[CODConfig] = None):
        self.cfg = cfg or CODConfig()
        self.baseline: Optional[CODBaseline] = None

    # ------------------------------------------------------------- probe grid
    def generate_probes(self, network) -> Dict[int, List[dict]]:
        """Fixed probe points per sector with LOS state and shadowing drawn once."""
        max_radius = network.cell_radius_m * self.cfg.max_radius_factor
        rng = np.random.RandomState(self.cfg.probe_seed)
        probes: Dict[int, List[dict]] = {}
        for i, s in enumerate(network.sectors):
            radii = rng.uniform(20, max_radius, self.cfg.n_probes_per_sector)
            angles = rng.uniform(0, 2 * np.pi, self.cfg.n_probes_per_sector)
            pts = []
            for r, a in zip(radii, angles):
                px, py = s["bx"] + r * np.cos(a), s["by"] + r * np.sin(a)
                _, _, d2d = nearest_wrapped_site(s["bx"], s["by"], network.shifts, px, py)
                is_los = bool(rng.random() < uma_los_probability(float(d2d)))
                sigma = (UMA_SHADOW_FADING["sigma_los_db"] if is_los
                         else UMA_SHADOW_FADING["sigma_nlos_db"])
                shadow_db = rng.normal(0, sigma) if network.apply_shadow_fading else 0.0
                pts.append({"x": px, "y": py, "is_los": is_los, "shadow_db": shadow_db})
            probes[i] = pts
        return probes

    @staticmethod
    def _probe_rsrp(network, sector_idx: int, probe: dict) -> float:
        """RSRP at a probe point: frozen LOS/shadowing, *current* tilt and power."""
        s = network.sectors[sector_idx]
        if not s["active"]:
            return -np.inf
        return float(sector_rx_power_dbm(
            s, probe["x"], probe["y"], shifts=network.shifts, fc_ghz=network.fc_ghz,
            bs_h=network.bs_height_m, ue_h=UE_HEIGHT_M,
            is_los=probe["is_los"], shadow_db=probe["shadow_db"]))

    def _measure(self, network, probes) -> Dict[int, float]:
        return {i: float(np.median([self._probe_rsrp(network, i, p) for p in pts]))
                for i, pts in probes.items()}

    # ------------------------------------------------------------- public API
    def calibrate(self, network) -> CODBaseline:
        """Record the healthy reference. Call once per network, before any fault."""
        probes = self.generate_probes(network)
        self.baseline = CODBaseline(probes=probes,
                                    load=network.cell_loads(),
                                    neighbor_rsrp=self._measure(network, probes))
        return self.baseline

    def detect(self, network) -> CODResult:
        """Run one detection sweep against the stored baseline."""
        if self.baseline is None:
            raise RuntimeError("Detector not calibrated -- call calibrate() on the "
                               "healthy network before injecting a fault.")
        live_load = network.cell_loads()
        live_rsrp = self._measure(network, self.baseline.probes)

        evidence: Dict[int, SectorEvidence] = {}
        for i in range(len(network.sectors)):
            base_load = self.baseline.load[i]
            load_ratio = (live_load[i] / base_load) if base_load > 0 else 1.0

            base_rsrp, now_rsrp = self.baseline.neighbor_rsrp[i], live_rsrp[i]
            if np.isfinite(base_rsrp) and np.isfinite(now_rsrp):
                rsrp_drop = base_rsrp - now_rsrp
            elif np.isfinite(base_rsrp):
                rsrp_drop = np.inf           # sector went silent entirely
            else:
                rsrp_drop = 0.0

            evidence[i] = SectorEvidence(
                sector_id=i, load_ratio=float(load_ratio), rsrp_drop_db=float(rsrp_drop),
                load_flag=bool(load_ratio < self.cfg.load_drop_ratio),
                rsrp_flag=bool(rsrp_drop > self.cfg.rsrp_drop_db))

        return CODResult(evidence=evidence,
                         suspected_sectors=[i for i, e in evidence.items() if e.flagged])
