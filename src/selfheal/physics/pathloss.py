"""UMa pathloss and LOS probability -- TR 38.901 Tables 7.4.1-1 and 7.4.2-1.

The notebook this repo is derived from carried three copies of the same
pathloss expression (per-UE loop, vectorised KPI engine, heatmap grid). Here
there is exactly one vectorised implementation, :func:`uma_pathloss_db_vec`,
and the scalar entry point delegates to it -- so the SINR a UE reports and the
SINR painted on the heat-map can never drift apart.
"""

from __future__ import annotations

import numpy as np

from ..config import C_LIGHT, UE_HEIGHT_M

__all__ = [
    "uma_los_probability",
    "uma_los_probability_vec",
    "uma_breakpoint_distance",
    "uma_pathloss_db",
    "uma_pathloss_db_vec",
]


def uma_los_probability(d2d_m: float) -> float:
    """LOS probability for a UMa link at 2-D distance ``d2d_m`` (TR 38.901 7.4.2-1)."""
    if d2d_m <= 18.0:
        return 1.0
    return 18.0 / d2d_m + np.exp(-d2d_m / 63.0) * (1.0 - 18.0 / d2d_m)


def uma_los_probability_vec(d2d_m: np.ndarray) -> np.ndarray:
    """Vectorised counterpart of :func:`uma_los_probability`."""
    d2d_m = np.asarray(d2d_m, dtype=float)
    return np.where(
        d2d_m <= 18.0,
        1.0,
        18.0 / d2d_m + np.exp(-d2d_m / 63.0) * (1.0 - 18.0 / d2d_m),
    )


def uma_breakpoint_distance(fc_hz: float, h_bs: float = 25.0,
                            h_ut: float = UE_HEIGHT_M, h_e: float = 1.0) -> float:
    """Breakpoint distance d'_BP with effective environment height ``h_e``."""
    return 4.0 * (h_bs - h_e) * (h_ut - h_e) * fc_hz / C_LIGHT


def uma_pathloss_db_vec(d2d_m, d3d_m, fc_ghz: float, h_bs: float = 25.0,
                        h_ut: float = UE_HEIGHT_M, is_los=True):
    """Vectorised UMa pathloss in dB.

    Parameters
    ----------
    d2d_m, d3d_m : array_like
        2-D and 3-D BS-UE separations in metres.
    fc_ghz : float
        Carrier frequency in GHz.
    is_los : array_like of bool
        Per-link LOS state. NLOS pathloss is ``max(PL_LOS, PL'_NLOS)`` as the
        specification requires.
    """
    d2d = np.asarray(d2d_m, dtype=float)
    d3d = np.asarray(d3d_m, dtype=float)
    d_bp = uma_breakpoint_distance(fc_ghz * 1e9, h_bs, h_ut)

    pl_los = np.where(
        d2d <= d_bp,
        28.0 + 22.0 * np.log10(d3d) + 20.0 * np.log10(fc_ghz),
        28.0 + 40.0 * np.log10(d3d) + 20.0 * np.log10(fc_ghz)
        - 9.0 * np.log10(d_bp ** 2 + (h_bs - h_ut) ** 2),
    )
    pl_nlos = np.maximum(
        pl_los,
        13.54 + 39.08 * np.log10(d3d) + 20.0 * np.log10(fc_ghz) - 0.6 * (h_ut - 1.5),
    )
    return np.where(np.asarray(is_los), pl_los, pl_nlos)


def uma_pathloss_db(d2d_m: float, d3d_m: float, fc_ghz: float, h_bs: float = 25.0,
                    h_ut: float = UE_HEIGHT_M, is_los: bool = True) -> float:
    """Scalar convenience wrapper around :func:`uma_pathloss_db_vec`."""
    return float(uma_pathloss_db_vec(d2d_m, d3d_m, fc_ghz, h_bs, h_ut, is_los))
