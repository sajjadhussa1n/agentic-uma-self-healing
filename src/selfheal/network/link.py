"""Link-level geometry and received power, shared by every consumer.

Three parts of the system need "what does sector *s* deliver at point (x, y)?":
the per-UE KPI engine, the COD probe measurements, and the SINR heat-map. They
all call in here, so a change to the wrap-around rule or the tilt convention
propagates everywhere at once.

Two flavours of received power are provided:

``sector_rx_power_dbm``
    Uses a **hard** per-link LOS draw. This is the UE-facing model: LOS state is
    drawn once at build time and frozen, so repeated evaluations isolate the
    effect of actuator changes rather than fresh randomness.

``sector_rx_power_linear_soft``
    Uses the **LOS probability** to blend LOS and NLOS power in the linear
    domain. This is for continuous maps, where every pixel is a location rather
    than a realised link and a hard draw would produce salt-and-pepper texture.
"""

from __future__ import annotations

import numpy as np

from ..config import UE_HEIGHT_M
from ..physics.antenna import element_gain_38901_vec
from ..physics.pathloss import (
    uma_los_probability_vec,
    uma_pathloss_db_vec,
)

__all__ = [
    "nearest_wrapped_site",
    "link_angles",
    "sector_rx_power_dbm",
    "sector_rx_power_linear_soft",
    "noise_power_dbm",
]


def noise_power_dbm(bandwidth_mhz: float, noise_figure_db: float) -> float:
    """Thermal noise floor over the full carrier bandwidth."""
    return -174.0 + 10 * np.log10(bandwidth_mhz * 1e6) + noise_figure_db


def nearest_wrapped_site(bx: float, by: float, shifts, x, y):
    """Closest image of site ``(bx, by)`` under the wrap-around torus.

    Returns ``(best_bx, best_by, d2d)`` broadcast over ``x``/``y``. With
    ``shifts=[]`` this degenerates to the plain Euclidean distance.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dmin = np.hypot(x - bx, y - by)
    best_bx = np.full_like(dmin, bx)
    best_by = np.full_like(dmin, by)
    for dx, dy in shifts:
        d = np.hypot(x - (bx + dx), y - (by + dy))
        mask = d < dmin
        dmin = np.where(mask, d, dmin)
        best_bx = np.where(mask, bx + dx, best_bx)
        best_by = np.where(mask, by + dy, best_by)
    return best_bx, best_by, np.maximum(dmin, 1.0)


def link_angles(sector, best_bx, best_by, x, y, bs_h: float, ue_h: float, d2d):
    """Zenith and boresight-relative azimuth angles for a vectorised link set."""
    dx, dy = np.asarray(x) - best_bx, np.asarray(y) - best_by
    boresight_math = 90.0 - sector["az"]
    phi = ((np.degrees(np.arctan2(dy, dx)) - boresight_math + 180) % 360) - 180
    theta = 90.0 - np.degrees(np.arctan2(bs_h - ue_h, d2d))
    return theta, phi


def sector_rx_power_dbm(sector, x, y, *, shifts, fc_ghz: float, bs_h: float,
                        ue_h: float = UE_HEIGHT_M, is_los=True, shadow_db=0.0):
    """Received power in dBm from one sector at points ``(x, y)``, hard LOS state."""
    best_bx, best_by, d2d = nearest_wrapped_site(sector["bx"], sector["by"], shifts, x, y)
    d3d = np.hypot(d2d, bs_h - ue_h)
    pl = uma_pathloss_db_vec(d2d, d3d, fc_ghz, bs_h, ue_h, is_los) + shadow_db
    theta, phi = link_angles(sector, best_bx, best_by, x, y, bs_h, ue_h, d2d)
    gain = element_gain_38901_vec(theta, phi, tilt_deg=sector["tilt_deg"])
    return sector["tx_power_dbm"] - pl + gain


def sector_rx_power_linear_soft(sector, x, y, *, shifts, fc_ghz: float, bs_h: float,
                                ue_h: float = UE_HEIGHT_M):
    """LOS-probability-weighted received power in linear units (for maps)."""
    best_bx, best_by, d2d = nearest_wrapped_site(sector["bx"], sector["by"], shifts, x, y)
    d3d = np.hypot(d2d, bs_h - ue_h)
    p_los = uma_los_probability_vec(d2d)
    pl_los = uma_pathloss_db_vec(d2d, d3d, fc_ghz, bs_h, ue_h, True)
    pl_nlos = uma_pathloss_db_vec(d2d, d3d, fc_ghz, bs_h, ue_h, False)
    theta, phi = link_angles(sector, best_bx, best_by, x, y, bs_h, ue_h, d2d)
    gain = element_gain_38901_vec(theta, phi, tilt_deg=sector["tilt_deg"])
    tx = sector["tx_power_dbm"]
    return (p_los * 10 ** ((tx - pl_los + gain) / 10)
            + (1.0 - p_los) * 10 ** ((tx - pl_nlos + gain) / 10))
