"""Sector geometry and the composite macro antenna pattern (TR 38.901 Table 7.3-1).

Sign convention (important, and the source of most tilt bugs):
a **negative** ``tilt_deg`` steers the beam **downward** toward ground UEs, so a
UE seen at depression angle ``eps`` is at peak gain when ``tilt_deg == -eps``.
Tilt is the primary compensation actuator, so this convention propagates into
the RL action space -- it is asserted in ``tests/test_physics.py``.
"""

from __future__ import annotations

import numpy as np

from ..config import (
    ANT_AMAX_DB,
    ANT_GMAX_DBI,
    ANT_H3DB_DEG,
    ANT_SLA_V_DB,
    ANT_V3DB_DEG,
)

__all__ = ["sector_angles_deg", "boresight_offset_deg", "element_gain_38901",
           "element_gain_38901_vec"]


def sector_angles_deg(bs_x, bs_y, bs_h, sector_az_deg, ue_x, ue_y, ue_h):
    """Return ``(theta, phi)`` in degrees for one BS-UE pair.

    ``theta`` is the zenith angle (90 deg = horizon, >90 deg = below horizon)
    and ``phi`` is the azimuth offset from the sector boresight in [-180, 180).
    Azimuths follow the compass convention (0 deg = north, clockwise), while
    ``arctan2`` works in the mathematical convention -- hence the 90-x flip.
    """
    dx, dy = ue_x - bs_x, ue_y - bs_y
    d2d = max(np.hypot(dx, dy), 1.0)
    dh = bs_h - ue_h
    absolute_az_math = np.degrees(np.arctan2(dy, dx))
    boresight_az_math = 90.0 - sector_az_deg
    phi = ((absolute_az_math - boresight_az_math + 180) % 360) - 180
    theta = 90.0 - np.degrees(np.arctan2(dh, d2d))
    return theta, phi


def boresight_offset_deg(sector_az_deg, target_x, target_y, bs_x, bs_y):
    """Azimuth offset (deg, wrapped to [-180, 180)) from boresight to a target point."""
    bearing_math = np.degrees(np.arctan2(target_y - bs_y, target_x - bs_x))
    return ((bearing_math - (90.0 - sector_az_deg) + 180) % 360) - 180


def element_gain_38901_vec(theta_deg, phi_deg, tilt_deg=0.0,
                           theta_3db=ANT_V3DB_DEG, phi_3db=ANT_H3DB_DEG,
                           sla_v=ANT_SLA_V_DB, a_max=ANT_AMAX_DB,
                           g_max_dbi=ANT_GMAX_DBI):
    """Vectorised composite sector gain in dBi."""
    theta_eff = np.asarray(theta_deg, dtype=float) - tilt_deg
    a_v = -np.minimum(12.0 * ((theta_eff - 90.0) / theta_3db) ** 2, sla_v)
    a_h = -np.minimum(12.0 * (np.asarray(phi_deg, dtype=float) / phi_3db) ** 2, a_max)
    return g_max_dbi - np.minimum(-(a_v + a_h), a_max)


def element_gain_38901(theta_deg, phi_deg, tilt_deg=0.0, **kwargs) -> float:
    """Scalar convenience wrapper around :func:`element_gain_38901_vec`."""
    return float(element_gain_38901_vec(theta_deg, phi_deg, tilt_deg, **kwargs))
