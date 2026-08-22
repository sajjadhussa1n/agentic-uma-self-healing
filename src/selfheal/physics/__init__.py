"""3GPP TR 38.901 link-level physics: pathloss, LOS state, antenna, shadowing."""

from .antenna import element_gain_38901, element_gain_38901_vec, sector_angles_deg
from .pathloss import (
    uma_breakpoint_distance,
    uma_los_probability,
    uma_pathloss_db,
    uma_pathloss_db_vec,
)
from .shadowing import generate_correlated_shadow_field

__all__ = [
    "uma_los_probability",
    "uma_breakpoint_distance",
    "uma_pathloss_db",
    "uma_pathloss_db_vec",
    "sector_angles_deg",
    "element_gain_38901",
    "element_gain_38901_vec",
    "generate_correlated_shadow_field",
]
