"""Gapless hexagonal honeycomb and tri-sector site placement (TR 36.942 4.4.1.1).

The layout is built from an axial hex lattice that is 3-coloured so that the
cells partition exactly into trios of mutually adjacent hexagons. One BS goes
at each trio's shared vertex, which gives ISD = 3R **exactly** and zero hexagon
overlap -- as opposed to the usual "place BSs on a lattice and draw hexagons
around them", which leaves seams at the sector boundaries.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

__all__ = [
    "axial_to_pixel",
    "hexagon_vertices_flat",
    "find_bs_sites",
    "sites_to_cells",
    "find_primitive_vectors",
    "complete_ring_num_sites",
    "generate_tri_sector_cells",
    "wraparound_shift_vectors",
]

Cell = Tuple[float, float, float]   # (bs_x, bs_y, azimuth_deg)


def axial_to_pixel(q: int, r: int, size: float) -> Tuple[float, float]:
    """Axial hex coordinates -> Cartesian centre, flat-top orientation."""
    x = size * 1.5 * q
    y = size * (np.sqrt(3) / 2 * q + np.sqrt(3) * r)
    return x, y


def hexagon_vertices_flat(cx: float, cy: float, r: float) -> List[Tuple[float, float]]:
    """Six vertices of a flat-top hexagon of circumradius ``r``."""
    angles = np.radians(np.arange(0, 360, 60))
    return [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in angles]


def find_bs_sites(R: float, half_extent: int, num_sites_needed: int) -> List[dict]:
    """Partition the hex lattice into non-overlapping trios; one BS per trio.

    Sites are sorted by distance from the lattice centroid and the first
    ``num_sites_needed`` are kept, so the deployment grows as concentric rings.
    The result is re-centred on the first (central) site.
    """
    sites = []
    for q in range(-half_extent, half_extent + 1):
        for r in range(-half_extent, half_extent + 1):
            if (q - r) % 3 != 0:            # exact 3-colouring of the lattice
                continue
            trio_axial = [(q, r), (q + 1, r), (q + 1, r - 1)]
            trio_centers = [axial_to_pixel(qq, rr, R) for qq, rr in trio_axial]
            sites.append({
                "bs_x": float(np.mean([c[0] for c in trio_centers])),
                "bs_y": float(np.mean([c[1] for c in trio_centers])),
                "served_centers": trio_centers,
            })

    cx0 = np.mean([s["bs_x"] for s in sites])
    cy0 = np.mean([s["bs_y"] for s in sites])
    sites.sort(key=lambda s: np.hypot(s["bs_x"] - cx0, s["bs_y"] - cy0))
    if len(sites) < num_sites_needed:
        raise ValueError("Increase half_extent to generate enough BS sites.")
    sites = sites[:num_sites_needed]

    ox, oy = sites[0]["bs_x"], sites[0]["bs_y"]
    for s in sites:
        s["bs_x"] -= ox
        s["bs_y"] -= oy
        s["served_centers"] = [(cx - ox, cy - oy) for cx, cy in s["served_centers"]]
    return sites


def sites_to_cells(sites: List[dict], R: float):
    """Expand sites into (bs_x, bs_y, azimuth) cells plus their hexagon polygons."""
    cells: List[Cell] = []
    hex_polys: Dict[Cell, List[Tuple[float, float]]] = {}
    for s in sites:
        bx, by = s["bs_x"], s["bs_y"]
        for (hx, hy) in s["served_centers"]:
            math_angle = np.degrees(np.arctan2(hy - by, hx - bx))
            az = (90 - math_angle) % 360        # compass azimuth of the boresight
            cells.append((bx, by, az))
            hex_polys[(bx, by, az)] = hexagon_vertices_flat(hx, hy, R)
    return cells, hex_polys


def find_primitive_vectors(sites: List[dict], isd_m: float):
    """Two shortest independent lattice vectors -- the basis for wrap-around."""
    others = sorted(
        [np.array([s["bs_x"], s["bs_y"]]) for s in sites
         if np.hypot(s["bs_x"], s["bs_y"]) > 1.0],
        key=lambda p: np.hypot(*p),
    )
    v1 = others[0]
    ang1 = np.degrees(np.arctan2(v1[1], v1[0]))
    for p in others[1:12]:
        if abs(np.hypot(*p) - np.hypot(*v1)) > 0.15 * isd_m:
            continue
        diff = abs(((np.degrees(np.arctan2(p[1], p[0])) - ang1 + 180) % 360) - 180)
        if 30 < diff < 150:
            return v1, p
    raise ValueError("Could not find a second independent lattice vector.")


def complete_ring_num_sites(min_sites: int = 19) -> Tuple[int, int]:
    """Smallest centred-hexagonal number ``3K^2+3K+1`` that is >= ``min_sites``."""
    k = 0
    while 3 * k ** 2 + 3 * k + 1 < min_sites:
        k += 1
    return 3 * k ** 2 + 3 * k + 1, k


def generate_tri_sector_cells(num_bs: int, isd_m: float, min_sites: int = 19,
                              enforce_spec_minimum: bool = True, verbose: bool = True):
    """Build the cell list for a tri-sector deployment.

    With ``enforce_spec_minimum`` the site count is rounded up to the nearest
    complete hexagonal ring of at least 19 sites, which is what TR 36.942
    requires for representative interference statistics. Turning it off is
    allowed but disables wrap-around, because a partial ring has no valid
    torus embedding.
    """
    R = isd_m / 3.0
    if enforce_spec_minimum:
        requested_sites = max(int(np.ceil(num_bs / 3)), min_sites)
        num_sites, k = complete_ring_num_sites(requested_sites)
        if verbose and num_sites * 3 != num_bs:
            print(f"[geometry] Adjusted to {num_sites} sites ({num_sites * 3} cells) -- "
                  f"nearest complete hex-ring layout meeting the {min_sites}-site minimum.")
        exact_count = num_sites
    else:
        exact_count = max(int(np.ceil(num_bs / 3)), 1)
        _, k = complete_ring_num_sites(exact_count)
        if verbose and exact_count < min_sites:
            print(f"[geometry] NOTE: {exact_count} sites is below the TR 36.942 "
                  f"{min_sites}-site minimum -- interference statistics will not match "
                  f"the reference deployment, and wrap-around is disabled.")

    half_extent = int(np.ceil(np.sqrt(max(exact_count, 19)))) * 3 + 6
    sites = find_bs_sites(R, half_extent, exact_count)
    cells, hex_polys = sites_to_cells(sites, R)
    is_complete_ring = (3 * k ** 2 + 3 * k + 1 == exact_count)
    v1_v2 = find_primitive_vectors(sites, isd_m) if is_complete_ring else None
    return cells, exact_count, k, hex_polys, v1_v2, is_complete_ring


def wraparound_shift_vectors(k: int, v1, v2) -> List[Tuple[float, float]]:
    """Six torus translation vectors that tile the deployment without edge effects."""
    shift = (k + 1) * np.asarray(v1) + k * np.asarray(v2)
    shifts = []
    for i in range(6):
        theta = np.radians(60 * i)
        rot = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
        shifts.append(tuple(rot @ shift))
    return shifts
