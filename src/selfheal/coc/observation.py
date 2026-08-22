"""Observation construction for the compensation policy.

Single source of truth for the feature vector, so a checkpoint trained by
:mod:`selfheal.coc.env` can be executed by :mod:`selfheal.coc.controller`
without any risk of the two drifting apart.

Layout (per controllable sector, 8 features)
--------------------------------------------
0. ``dist_norm``     distance from the sector to the failure centroid
1. ``tilt_norm``     current electrical tilt
2. ``power_norm``    current transmit power, referenced to nominal
3. ``load_norm``     attached UEs / nominal capacity
4. ``mean_sinr``     mean SINR of the UEs this sector serves
5. ``facing``        cos(angle between boresight and bearing-to-failure)
6. ``victim_reach``  share of victims within 1.5 cell radii of this sector
7. ``absorbed``      share of victims this sector has *already* picked up

Features 5-7 are the ones that make the problem learnable: without them the
policy can tell how far a sector is from the hole but not whether it is even
pointed at it, and it wastes its action budget on sectors whose main beam faces
the other way. Three global features follow: victim outage rate, victim SINR
loss, and the fraction of the step budget remaining.
"""

from __future__ import annotations

import numpy as np

from ..physics.antenna import boresight_offset_deg

__all__ = ["N_SECTOR_FEATURES", "N_GLOBAL_FEATURES", "base_observation",
           "augment_with_prior", "observation_dim"]

N_SECTOR_FEATURES = 8
N_PRIOR_FEATURES = 2
N_GLOBAL_FEATURES = 3


def observation_dim(n_neighbor_sectors: int, with_prior: bool = False) -> int:
    per_sector = N_SECTOR_FEATURES + (N_PRIOR_FEATURES if with_prior else 0)
    return n_neighbor_sectors * per_sector + N_GLOBAL_FEATURES


def base_observation(scope) -> np.ndarray:
    """Build the 8-per-sector + 3 global observation for an :class:`OutageScope`."""
    net = scope.network
    fx, fy = scope.failure_centroid()
    cell_r = net.cell_radius_m

    after_ues = net.compute_kpis()
    load = {i: 0 for i in range(len(net.sectors))}
    sinr_sum = {i: 0.0 for i in range(len(net.sectors))}
    for u in after_ues:
        if u["serving_cell"] is not None:
            load[u["serving_cell"]] += 1
            sinr_sum[u["serving_cell"]] += u["sinr_db"] if np.isfinite(u["sinr_db"]) else -20.0

    victim_pos = scope.victim_positions()
    n_victims = max(len(victim_pos), 1)

    feats = []
    for i in scope.neighbor_ids:
        s = net.sectors[i]
        dist_norm = np.hypot(s["bx"] - fx, s["by"] - fy) / (net.isd_m * 2)
        tilt_norm = s["tilt_deg"] / 10.0
        power_norm = (s["tx_power_dbm"] - 43.0) / 10.0
        load_norm = load[i] / scope.nominal_capacity_ue
        mean_sinr = (sinr_sum[i] / load[i] if load[i] > 0 else 0.0) / 20.0

        facing = np.cos(np.radians(boresight_offset_deg(s["az"], fx, fy, s["bx"], s["by"])))
        reachable = sum(1 for (vx, vy) in victim_pos
                        if np.hypot(vx - s["bx"], vy - s["by"]) <= 1.5 * cell_r)
        victim_reach = reachable / n_victims
        absorbed = sum(1 for idx in scope.victim_idx
                       if after_ues[idx]["serving_cell"] == i) / n_victims

        feats.extend([dist_norm, tilt_norm, power_norm, load_norm, mean_sinr,
                      facing, victim_reach, absorbed])

    report = scope.prev_report
    feats.extend([
        report.victim_outage_rate_pct / 100.0,
        float(np.clip(report.victim_mean_delta_sinr_db / 20.0, -2, 2)),
        (scope.max_steps - scope.step_count) / scope.max_steps,
    ])
    return np.array(feats, dtype=np.float32)


def augment_with_prior(scope, base_obs: np.ndarray) -> np.ndarray:
    """Append the prior's proposal to each sector block (residual RL convention).

    A residual policy that cannot see what it is correcting has to infer the
    prior's action from its effects; showing it directly is what turns the task
    into a small bounded correction instead of a re-derivation.
    """
    n = scope.n_neighbor_sectors
    per_sector = base_obs[:-N_GLOBAL_FEATURES].reshape(n, N_SECTOR_FEATURES)
    prior = np.asarray(scope.current_prior, dtype=np.float32).reshape(n, N_PRIOR_FEATURES)
    merged = np.concatenate([per_sector, prior], axis=1).reshape(-1)
    return np.concatenate([merged, base_obs[-N_GLOBAL_FEATURES:]]).astype(np.float32)
