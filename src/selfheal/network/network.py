"""The mutable network object: per-sector state, faults, actuators, KPIs.

``UmaNetwork`` is deliberately *stateful*. Tilt, transmit power and the
active/failed flag persist on each sector, outage injection and compensation
mutate them in place, and the propagation randomness (LOS draws, shadow fields)
is frozen at build time. That combination is what makes a compensation episode
meaningful: successive KPI evaluations differ **only** because the agent moved
an actuator.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import (
    DEFAULT_TILT_DEG,
    HARDWARE_RESOLUTION_DEFAULTS,
    POWER_LIMITS_DBM,
    SCENARIO_DEFAULTS,
    TILT_LIMITS_DEG,
    UE_HEIGHT_M,
    UMA_SHADOW_FADING,
)
from .link import noise_power_dbm, sector_rx_power_dbm

__all__ = ["UmaNetwork"]

SiteKey = Tuple[float, float]


class UmaNetwork:
    """A tri-sector UMa deployment with mutable per-sector state."""

    # ------------------------------------------------------------------ setup
    def __init__(self, cells, hex_polys, isd_m, fc_ghz, bandwidth_mhz,
                 bs_tx_power_dbm, noise_figure_db, wraparound_shifts, num_sites,
                 apply_shadow_fading: bool = True, dcorr_m: float = 50.0,
                 scenario: str = "UMa", hardware_resolution=None):
        self.isd_m = isd_m
        self.fc_ghz = fc_ghz
        self.bandwidth_mhz = bandwidth_mhz
        self.noise_figure_db = noise_figure_db
        self.shifts = wraparound_shifts
        self.num_sites = num_sites
        self.apply_shadow_fading = apply_shadow_fading
        self.dcorr_m = dcorr_m
        self.hex_polys = hex_polys
        self.scenario = scenario
        self.hw_res = self._resolve_hardware_resolution(hardware_resolution, scenario)

        self.sectors: List[dict] = [
            {"bx": bx, "by": by, "az": az, "tilt_deg": DEFAULT_TILT_DEG,
             "tx_power_dbm": bs_tx_power_dbm, "active": True}
            for (bx, by, az) in cells
        ]

        # populated by the factory
        self.ue_positions: List[Tuple[float, float]] = []
        self.los_draws: List[List[bool]] = []
        self.site_index: Dict[SiteKey, int] = {}
        self.shadow_fields: Optional[List[np.ndarray]] = None

    @staticmethod
    def _resolve_hardware_resolution(override, scenario):
        if override is None:
            return HARDWARE_RESOLUTION_DEFAULTS.get(scenario,
                                                    HARDWARE_RESOLUTION_DEFAULTS["default"])
        if isinstance(override, str):
            return HARDWARE_RESOLUTION_DEFAULTS.get(override,
                                                    HARDWARE_RESOLUTION_DEFAULTS["default"])
        return override

    # -------------------------------------------------------------- properties
    @property
    def cells(self) -> List[Tuple[float, float, float]]:
        return [(s["bx"], s["by"], s["az"]) for s in self.sectors]

    @property
    def bs_height_m(self) -> float:
        return SCENARIO_DEFAULTS[self.scenario]["bs_height_m"]

    @property
    def cell_radius_m(self) -> float:
        return self.isd_m / 3.0

    @property
    def site_coords(self) -> List[SiteKey]:
        return sorted(set((s["bx"], s["by"]) for s in self.sectors))

    @property
    def failed_sector_ids(self) -> List[int]:
        return [i for i, s in enumerate(self.sectors) if not s["active"]]

    def sector_state(self) -> List[dict]:
        """Deep-enough copy of sector state for animation frames and logging."""
        return [dict(s) for s in self.sectors]

    # ------------------------------------------------------------ fault model
    def trigger_outage(self, sector_id: int) -> None:
        """Fail a single sector (e.g. one RRU / one carrier)."""
        self.sectors[sector_id]["active"] = False

    def restore_sector(self, sector_id: int) -> None:
        self.sectors[sector_id]["active"] = True

    def _site_key(self, sector_id: int) -> SiteKey:
        s = self.sectors[sector_id]
        return (s["bx"], s["by"])

    def sectors_at_site(self, sector_id: int) -> List[int]:
        key = self._site_key(sector_id)
        return [i for i, s in enumerate(self.sectors) if (s["bx"], s["by"]) == key]

    def trigger_site_outage(self, sector_id: int) -> List[int]:
        """Fail the whole site (all three sectors) -- the sleeping-cell case."""
        ids = self.sectors_at_site(sector_id)
        for idx in ids:
            self.sectors[idx]["active"] = False
        return ids

    def restore_site(self, sector_id: int) -> List[int]:
        ids = self.sectors_at_site(sector_id)
        for idx in ids:
            self.sectors[idx]["active"] = True
        return ids

    def restore_all(self) -> None:
        for s in self.sectors:
            s["active"] = True

    # --------------------------------------------------------------- actuators
    def apply_compensation(self, sector_id: int, raw_tilt_delta: float,
                           raw_power_delta_db: float, hardware_resolution=None):
        """Apply a continuous action, quantised to real RET/power-step resolution.

        Quantisation happens **inside the environment**, never inside the policy,
        so the policy keeps a smooth continuous action space and gradient flow is
        unaffected while the applied command is still physically realisable.
        """
        res = (self._resolve_hardware_resolution(hardware_resolution, self.scenario)
               if hardware_resolution is not None else self.hw_res)
        tilt_step, power_step = res["tilt_step_deg"], res["power_step_db"]
        q_tilt = np.round(raw_tilt_delta / tilt_step) * tilt_step
        q_power = np.round(raw_power_delta_db / power_step) * power_step

        s = self.sectors[sector_id]
        s["tilt_deg"] = float(np.clip(s["tilt_deg"] + q_tilt, *TILT_LIMITS_DEG))
        s["tx_power_dbm"] = float(np.clip(s["tx_power_dbm"] + q_power, *POWER_LIMITS_DBM))
        return float(q_tilt), float(q_power)

    # -------------------------------------------------------------- KPI engine
    def rx_power_matrix(self) -> Tuple[np.ndarray, List[int]]:
        """``(n_active_sectors, n_ue)`` received power in dBm, plus the sector ids."""
        ue_x = np.array([p[0] for p in self.ue_positions])
        ue_y = np.array([p[1] for p in self.ue_positions])
        active_idx = [i for i, s in enumerate(self.sectors) if s["active"]]
        if not active_idx:
            return np.full((0, len(ue_x)), -np.inf), []

        rx = np.full((len(active_idx), len(ue_x)), -np.inf)
        for row, sec_idx in enumerate(active_idx):
            is_los = np.asarray(self.los_draws[sec_idx])
            shadow_db = 0.0
            if self.apply_shadow_fading:
                sigma = np.where(is_los, UMA_SHADOW_FADING["sigma_los_db"],
                                 UMA_SHADOW_FADING["sigma_nlos_db"])
                site = self.site_index[(self.sectors[sec_idx]["bx"],
                                        self.sectors[sec_idx]["by"])]
                shadow_db = np.asarray(self.shadow_fields[site]) * sigma
            rx[row, :] = sector_rx_power_dbm(
                self.sectors[sec_idx], ue_x, ue_y, shifts=self.shifts,
                fc_ghz=self.fc_ghz, bs_h=self.bs_height_m, ue_h=UE_HEIGHT_M,
                is_los=is_los, shadow_db=shadow_db)
        return rx, active_idx

    def compute_kpis(self) -> List[dict]:
        """Per-UE association, RSRP, SINR and Shannon throughput.

        Association is max-RSRP over active sectors; interference is the sum of
        every other active sector's received power (full-buffer, reuse-1).
        """
        ue_x = np.array([p[0] for p in self.ue_positions])
        ue_y = np.array([p[1] for p in self.ue_positions])
        n_ue = len(ue_x)
        rx_matrix, active_idx = self.rx_power_matrix()

        if not active_idx:
            return [{"x": float(x), "y": float(y), "serving_cell": None,
                     "rx_power_dbm": -np.inf, "sinr_db": -np.inf,
                     "throughput_mbps": 0.0} for x, y in zip(ue_x, ue_y)]

        noise_linear = 10 ** (noise_power_dbm(self.bandwidth_mhz, self.noise_figure_db) / 10)
        rx_lin = 10 ** (rx_matrix / 10)
        best_row = np.argmax(rx_matrix, axis=0)
        signal = rx_lin[best_row, np.arange(n_ue)]
        interference = rx_lin.sum(axis=0) - signal
        sinr_db = 10 * np.log10(signal / (interference + noise_linear))
        throughput = self.bandwidth_mhz * np.log2(1 + np.maximum(10 ** (sinr_db / 10), 1e-15))
        serving = np.array(active_idx)[best_row]

        return [{"x": float(ue_x[i]), "y": float(ue_y[i]),
                 "serving_cell": int(serving[i]),
                 "rx_power_dbm": float(rx_matrix[best_row[i], i]),
                 "sinr_db": float(sinr_db[i]),
                 "throughput_mbps": float(throughput[i])} for i in range(n_ue)]

    def cell_loads(self, ue_records=None) -> Dict[int, int]:
        """Number of attached UEs per sector id (a proxy for PRB utilisation)."""
        ue_records = self.compute_kpis() if ue_records is None else ue_records
        loads = {i: 0 for i in range(len(self.sectors))}
        for u in ue_records:
            if u["serving_cell"] is not None:
                loads[u["serving_cell"]] += 1
        return loads

    def summary(self, coverage_threshold_db: float = 0.0) -> dict:
        """Headline network health, used by the CLI and the agent status node."""
        ues = self.compute_kpis()
        sinrs = np.array([u["sinr_db"] if np.isfinite(u["sinr_db"]) else -30.0 for u in ues])
        thr = np.array([u["throughput_mbps"] for u in ues])
        return {
            "n_sectors": len(self.sectors),
            "n_failed": len(self.failed_sector_ids),
            "n_ue": len(ues),
            "mean_sinr_db": float(sinrs.mean()),
            "p5_sinr_db": float(np.percentile(sinrs, 5)),
            "mean_throughput_mbps": float(thr.mean()),
            "coverage_pct": float(100 * np.mean(sinrs >= coverage_threshold_db)),
            "ues_in_outage": int(np.sum(sinrs < coverage_threshold_db)),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"UmaNetwork(sites={self.num_sites}, sectors={len(self.sectors)}, "
                f"ues={len(self.ue_positions)}, fc={self.fc_ghz}GHz, "
                f"failed={self.failed_sector_ids})")
