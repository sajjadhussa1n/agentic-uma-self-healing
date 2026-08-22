"""UE deployment inside the actual coverage footprint.

Rejection sampling against the honeycomb polygons rather than a rectangular
bounding box: the bounding box of a hex layout has dead corners outside any
cell, and UEs dropped there would inflate the outage rate before a single
failure is injected.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from matplotlib.path import Path

__all__ = ["sample_ue_in_coverage"]


def sample_ue_in_coverage(hex_polys: Dict, num_ue: int,
                          x_bounds: Tuple[float, float],
                          y_bounds: Tuple[float, float],
                          rng: np.random.RandomState) -> List[Tuple[float, float]]:
    """Uniformly sample ``num_ue`` positions inside the union of the hexagons."""
    polys = list(hex_polys.values())
    centers = np.array([[np.mean([p[0] for p in poly]), np.mean([p[1] for p in poly])]
                        for poly in polys])
    paths = [Path(poly) for poly in polys]

    ues: List[Tuple[float, float]] = []
    attempts, max_attempts = 0, num_ue * 200
    while len(ues) < num_ue and attempts < max_attempts:
        x, y = rng.uniform(*x_bounds), rng.uniform(*y_bounds)
        attempts += 1
        nearest = int(np.argmin(np.hypot(centers[:, 0] - x, centers[:, 1] - y)))
        if paths[nearest].contains_point((x, y)):
            ues.append((x, y))
    if len(ues) < num_ue:
        raise RuntimeError("Could not place enough UEs within coverage -- check bounds.")
    return ues
