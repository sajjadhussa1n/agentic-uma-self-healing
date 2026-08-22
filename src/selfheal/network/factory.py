"""Network factory: one call builds a fully seeded, reproducible deployment."""

from __future__ import annotations

import numpy as np

from ..config import SCENARIO_DEFAULTS, UMA_SHADOW_FADING, NetworkConfig
from ..physics.pathloss import uma_los_probability_vec
from ..physics.shadowing import generate_correlated_shadow_field
from .deployment import sample_ue_in_coverage
from .geometry import generate_tri_sector_cells, wraparound_shift_vectors
from .link import nearest_wrapped_site
from .network import UmaNetwork

__all__ = ["build_uma_network", "build_from_config"]


def build_uma_network(num_cells: int = 57, num_ue: int = 300, fc_ghz: float = 3.5,
                      bandwidth_mhz: float = 20.0, bs_tx_power_dbm: float = 43.0,
                      noise_figure_db: float = 7.0, seed: int = 42,
                      wraparound: bool = True, enforce_spec_minimum: bool = True,
                      apply_shadow_fading: bool = True, scenario: str = "UMa",
                      hardware_resolution=None, verbose: bool = True) -> UmaNetwork:
    """Build a tri-sector UMa network with frozen propagation randomness.

    Everything stochastic -- UE positions, per-link LOS state, per-site shadow
    fields -- is drawn here from ``seed`` and then never re-drawn. Two networks
    built with the same seed are bit-identical, which is what makes the paired
    ablation ladder in :mod:`selfheal.evaluation` statistically meaningful.
    """
    rng = np.random.RandomState(seed)
    isd = SCENARIO_DEFAULTS[scenario]["isd_m"]

    cells, num_sites, k, hex_polys, v1_v2, is_complete_ring = generate_tri_sector_cells(
        num_cells, isd, enforce_spec_minimum=enforce_spec_minimum, verbose=verbose)
    effective_wraparound = wraparound and is_complete_ring
    shifts = wraparound_shift_vectors(k, *v1_v2) if effective_wraparound else []

    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    x_bounds = (min(xs) - isd * 0.1, max(xs) + isd * 0.1)
    y_bounds = (min(ys) - isd * 0.1, max(ys) + isd * 0.1)
    ue_positions = sample_ue_in_coverage(hex_polys, num_ue, x_bounds, y_bounds, rng)

    net = UmaNetwork(cells, hex_polys, isd, fc_ghz, bandwidth_mhz, bs_tx_power_dbm,
                     noise_figure_db, shifts, num_sites, apply_shadow_fading,
                     dcorr_m=UMA_SHADOW_FADING["dcorr_m"], scenario=scenario,
                     hardware_resolution=hardware_resolution)
    net.ue_positions = ue_positions

    # --- frozen per-link LOS state -----------------------------------------
    ue_x = np.array([p[0] for p in ue_positions])
    ue_y = np.array([p[1] for p in ue_positions])
    net.los_draws = []
    for (bx, by, _az) in cells:
        _, _, d2d = nearest_wrapped_site(bx, by, shifts, ue_x, ue_y)
        p_los = uma_los_probability_vec(d2d)
        net.los_draws.append(list(rng.random(len(ue_x)) < p_los))

    # --- frozen per-site shadow fields --------------------------------------
    site_ids = sorted(set((bx, by) for bx, by, _ in cells))
    net.site_index = {s: i for i, s in enumerate(site_ids)}
    net.shadow_fields = (
        [generate_correlated_shadow_field(ue_positions, UMA_SHADOW_FADING["dcorr_m"],
                                          seed=seed * 1000 + i)
         for i in range(len(site_ids))]
        if apply_shadow_fading else None)
    return net


def build_from_config(cfg: NetworkConfig, verbose: bool = True) -> UmaNetwork:
    """Build a network from a :class:`~selfheal.config.NetworkConfig`."""
    return build_uma_network(
        num_cells=cfg.num_cells, num_ue=cfg.num_ue, fc_ghz=cfg.fc_ghz,
        bandwidth_mhz=cfg.bandwidth_mhz, bs_tx_power_dbm=cfg.bs_tx_power_dbm,
        noise_figure_db=cfg.noise_figure_db, seed=cfg.seed,
        wraparound=cfg.wraparound, enforce_spec_minimum=cfg.enforce_spec_minimum,
        apply_shadow_fading=cfg.apply_shadow_fading, scenario=cfg.scenario,
        hardware_resolution=cfg.hardware_resolution, verbose=verbose)
