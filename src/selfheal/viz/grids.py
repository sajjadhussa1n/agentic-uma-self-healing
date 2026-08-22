"""Continuous SINR and coverage grids rendered from the network's *current* state.

The grid reads the same mutable sector state as the KPI engine -- tilt, transmit
power and the active flag -- through the same
:mod:`~selfheal.network.link` helpers. A failed sector contributes nothing, and
a sector the agent has just re-tilted contributes its new pattern, so the
heat-map in a frame always agrees with the numbers printed beside it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..config import UE_HEIGHT_M
from ..network.link import noise_power_dbm, sector_rx_power_linear_soft

__all__ = ["SinrGrid", "compute_sinr_grid"]


@dataclass
class SinrGrid:
    """A sampled SINR field with the extent needed to draw it."""

    x: np.ndarray
    y: np.ndarray
    sinr_db: np.ndarray

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        return (float(self.x.min()), float(self.x.max()),
                float(self.y.min()), float(self.y.max()))

    def coverage_mask(self, threshold_db: float = 0.0) -> np.ndarray:
        return (self.sinr_db >= threshold_db).astype(float)

    def area_coverage_pct(self, threshold_db: float = 0.0) -> float:
        return float(100 * self.coverage_mask(threshold_db).mean())


def compute_sinr_grid(network, resolution: int = 130,
                      margin_factor: float = 1.5) -> Optional[SinrGrid]:
    """Sample the downlink SINR over the deployment footprint.

    Returns ``None`` if every sector is down, so callers can skip a frame
    instead of raising in the middle of an animation.
    """
    active = [s for s in network.sectors if s["active"]]
    if not active:
        return None

    margin = network.cell_radius_m * margin_factor
    xs = [s["bx"] for s in network.sectors]
    ys = [s["by"] for s in network.sectors]
    gx = np.linspace(min(xs) - margin, max(xs) + margin, resolution)
    gy = np.linspace(min(ys) - margin, max(ys) + margin, resolution)
    grid_x, grid_y = np.meshgrid(gx, gy)

    rx = np.stack([
        sector_rx_power_linear_soft(s, grid_x, grid_y, shifts=network.shifts,
                                    fc_ghz=network.fc_ghz, bs_h=network.bs_height_m,
                                    ue_h=UE_HEIGHT_M)
        for s in active
    ], axis=0)

    noise_linear = 10 ** (noise_power_dbm(network.bandwidth_mhz, network.noise_figure_db) / 10)
    signal = rx.max(axis=0)
    interference = rx.sum(axis=0) - signal
    sinr_db = 10 * np.log10(signal / (interference + noise_linear))
    return SinrGrid(x=grid_x, y=grid_y, sinr_db=sinr_db)
