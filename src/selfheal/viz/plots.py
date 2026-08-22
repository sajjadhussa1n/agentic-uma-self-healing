"""Static figures: network state panels, healing curves, ablation summaries.

The drawing primitives (``draw_sector_overlay``, ``draw_sinr_panel``,
``draw_coverage_panel``) are factored out so the animation frames and the
publication figures are literally the same code -- an animation that renders
differently from the figure in the paper is a bug waiting to be discovered by a
reviewer.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless by default; scripts save files rather than pop windows

import matplotlib.cm as cm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

from ..config import VizConfig  # noqa: E402
from .grids import SinrGrid, compute_sinr_grid  # noqa: E402

__all__ = [
    "draw_sector_overlay",
    "draw_association_panel",
    "draw_sinr_panel",
    "draw_coverage_panel",
    "plot_network_state",
    "plot_healing_curves",
    "plot_ladder_summary",
]

COVERAGE_CMAP = ListedColormap(["#f28b82", "#b7e1a1"])   # outage red / covered green


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------
def draw_sector_overlay(ax, sectors, hex_polys, cell_radius: float,
                        highlight: Optional[Sequence[int]] = None) -> None:
    """Boresight arrows for live sectors, hatched red cells for failed ones."""
    highlight = set(highlight or [])
    for i, s in enumerate(sectors):
        poly = hex_polys[(s["bx"], s["by"], s["az"])]
        if not s["active"]:
            ax.add_patch(MplPolygon(poly, closed=True, facecolor="none", edgecolor="red",
                                    hatch="//", linewidth=1.2, alpha=0.9, zorder=8))
            ax.plot(s["bx"], s["by"], "x", color="red", markersize=11,
                    markeredgewidth=2.4, zorder=9)
        else:
            hx = np.mean([p[0] for p in poly])
            hy = np.mean([p[1] for p in poly])
            colour = "#1f4ed8" if i in highlight else "black"
            width = 2.0 if i in highlight else 1.0
            ax.arrow(s["bx"], s["by"], 0.35 * (hx - s["bx"]), 0.35 * (hy - s["by"]),
                     head_width=cell_radius * 0.08, color=colour, linewidth=width,
                     length_includes_head=True, zorder=6)
    for x, y in sorted({(s["bx"], s["by"]) for s in sectors}):
        ax.plot(x, y, "s", color="black", markersize=5, zorder=7)


def draw_association_panel(ax, sectors, hex_polys, ue_records, cell_radius,
                           highlight=None) -> None:
    """Which site serves which UE -- the panel that makes reselection visible."""
    site_coords = sorted({(s["bx"], s["by"]) for s in sectors})
    palette = cm.Set2(np.linspace(0, 1, max(len(site_coords), 3)))
    colour_of = {c: palette[i % len(palette)] for i, c in enumerate(site_coords)}

    for s in sectors:
        if s["active"]:
            ax.add_patch(MplPolygon(hex_polys[(s["bx"], s["by"], s["az"])], closed=True,
                                    facecolor=colour_of[(s["bx"], s["by"])],
                                    edgecolor="gray", alpha=0.32, linewidth=0.6))
    for u in ue_records:
        if u["serving_cell"] is None:
            ax.scatter(u["x"], u["y"], color="red", s=30, marker="x", linewidths=1.4, zorder=4)
        else:
            s = sectors[u["serving_cell"]]
            ax.scatter(u["x"], u["y"], color=colour_of[(s["bx"], s["by"])], s=15,
                       edgecolors="none", zorder=4)
    draw_sector_overlay(ax, sectors, hex_polys, cell_radius, highlight)
    ax.set_title("Site / sector association", fontweight="bold", fontsize=10)
    ax.set_aspect("equal")


def draw_sinr_panel(ax, grid: SinrGrid, sectors, hex_polys, ue_records, cell_radius,
                    cfg: VizConfig, victim_idx=None, highlight=None, colorbar=True):
    """SINR heat-map with UEs coloured on the same scale; victims ringed."""
    im = ax.imshow(grid.sinr_db, origin="lower", extent=grid.extent, cmap="RdYlGn",
                   vmin=cfg.sinr_vmin, vmax=cfg.sinr_vmax, aspect="equal",
                   interpolation="bilinear", zorder=1)
    sinrs = [u["sinr_db"] if np.isfinite(u["sinr_db"]) else cfg.sinr_vmin - 10
             for u in ue_records]
    ax.scatter([u["x"] for u in ue_records], [u["y"] for u in ue_records], c=sinrs,
               cmap="RdYlGn", vmin=cfg.sinr_vmin, vmax=cfg.sinr_vmax, s=18,
               edgecolors="black", linewidths=0.25, zorder=5)
    if victim_idx:
        ax.scatter([ue_records[i]["x"] for i in victim_idx],
                   [ue_records[i]["y"] for i in victim_idx], facecolors="none",
                   edgecolors="#1f4ed8", s=64, linewidths=1.1, zorder=6,
                   label="victim UEs")
    draw_sector_overlay(ax, sectors, hex_polys, cell_radius, highlight)
    ax.set_title("SINR map (dB)", fontweight="bold", fontsize=10)
    ax.set_aspect("equal")
    return im


def draw_coverage_panel(ax, grid: SinrGrid, sectors, hex_polys, ue_records, cell_radius,
                        threshold_db: float = 0.0, highlight=None, victim_idx=None,
                        annotate: bool = True) -> None:
    """Binary coverage: served area green, hole red, UEs marked by state.

    When ``victim_idx`` is given the victims are drawn large and everyone else
    is faded: in a 57-cell network the ~30% of UEs that sit below 0 dB for
    ordinary cell-edge reasons would otherwise drown out the handful that the
    failure actually stranded.
    """
    ax.imshow(grid.coverage_mask(threshold_db), origin="lower", extent=grid.extent,
              cmap=COVERAGE_CMAP, vmin=0, vmax=1, aspect="equal",
              interpolation="nearest", zorder=1, alpha=0.75)

    victims = set(victim_idx or [])
    is_covered = [bool(np.isfinite(u["sinr_db"]) and u["sinr_db"] >= threshold_db)
                  for u in ue_records]
    bg_alpha = 0.35 if victims else 1.0
    bg_size = 8 if victims else 15

    covered = [u for i, (u, ok) in enumerate(zip(ue_records, is_covered))
               if ok and i not in victims]
    outage = [u for i, (u, ok) in enumerate(zip(ue_records, is_covered))
              if not ok and i not in victims]
    if covered:
        ax.scatter([u["x"] for u in covered], [u["y"] for u in covered],
                   color="#1a7f37", s=bg_size, alpha=bg_alpha, zorder=4)
    if outage:
        ax.scatter([u["x"] for u in outage], [u["y"] for u in outage], color="#c0392b",
                   s=bg_size * 2, marker="x", linewidths=1.2, alpha=bg_alpha, zorder=4)

    if victims:
        v_ok = [i for i in victims if is_covered[i]]
        v_bad = [i for i in victims if not is_covered[i]]
        if v_ok:
            ax.scatter([ue_records[i]["x"] for i in v_ok], [ue_records[i]["y"] for i in v_ok],
                       color="#1a7f37", s=58, edgecolors="#0b3d1c", linewidths=1.1,
                       zorder=7, label="victim restored")
        if v_bad:
            ax.scatter([ue_records[i]["x"] for i in v_bad], [ue_records[i]["y"] for i in v_bad],
                       color="#c0392b", marker="X", s=76, edgecolors="black",
                       linewidths=0.8, zorder=8, label="victim in outage")

    draw_sector_overlay(ax, sectors, hex_polys, cell_radius, highlight)
    if annotate:
        pct_area = grid.area_coverage_pct(threshold_db)
        pct_ue = 100 * sum(is_covered) / max(len(ue_records), 1)
        ax.text(0.02, 0.98, f"Area covered: {pct_area:.1f}%\nUEs covered: {pct_ue:.1f}%",
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="grey", alpha=0.85))
    ax.set_title(f"Coverage map (SINR >= {threshold_db:.0f} dB)",
                 fontweight="bold", fontsize=10)
    ax.set_aspect("equal")


# --------------------------------------------------------------------------
# composed figures
# --------------------------------------------------------------------------
def plot_network_state(network, title: str = "UMa network", cfg: Optional[VizConfig] = None,
                       coverage_threshold_db: float = 0.0, victim_idx=None,
                       highlight=None, save_path: Optional[str] = None, show: bool = False):
    """Three-panel snapshot: association, SINR map, binary coverage."""
    cfg = cfg or VizConfig()
    ue_records = network.compute_kpis()
    grid = compute_sinr_grid(network, cfg.grid_resolution)
    if grid is None:
        raise ValueError("All sectors are down -- nothing to plot.")

    fig, axes = plt.subplots(1, 3, figsize=cfg.figsize, dpi=cfg.dpi)
    n_failed = len(network.failed_sector_ids)
    fig.suptitle(f"{title}   (R={network.cell_radius_m:.0f} m, ISD={network.isd_m:.0f} m, "
                 f"wrap-around={'on' if network.shifts else 'off'}, "
                 f"failed sectors={n_failed})", fontweight="bold", y=1.02)

    draw_association_panel(axes[0], network.sectors, network.hex_polys, ue_records,
                           network.cell_radius_m, highlight)
    im = draw_sinr_panel(axes[1], grid, network.sectors, network.hex_polys, ue_records,
                         network.cell_radius_m, cfg, victim_idx, highlight)
    fig.colorbar(im, ax=axes[1], shrink=0.78, label="SINR (dB)")
    draw_coverage_panel(axes[2], grid, network.sectors, network.hex_polys, ue_records,
                        network.cell_radius_m, coverage_threshold_db, highlight,
                        victim_idx=victim_idx)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    if show:  # pragma: no cover - interactive
        plt.show()
    else:
        plt.close(fig)
    return ue_records


def plot_healing_curves(history: List, baseline_report, save_path: Optional[str] = None,
                        title: str = "Compensation trajectory", dpi: int = 110):
    """Victim outage rate, victim SINR, and neighbour load metrics per step."""
    steps = [0] + [r.step for r in history]
    outage = [baseline_report.victim_outage_rate_pct] + [r.victim_outage_rate_pct for r in history]
    sinr = [baseline_report.victim_mean_sinr_after_db] + \
           [r.victim_mean_sinr_after_db for r in history]
    overload = [baseline_report.neighbor_overload_index] + \
               [r.neighbor_overload_index for r in history]
    fairness = [baseline_report.jains_fairness_index] + [r.jains_fairness_index for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=dpi)
    fig.suptitle(title, fontweight="bold")

    axes[0].plot(steps, outage, "o-", color="#c0392b", linewidth=2)
    axes[0].set_xlabel("compensation step")
    axes[0].set_ylabel("victim outage rate (%)")
    axes[0].set_title("Objective: victims restored", fontsize=10, fontweight="bold")
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, sinr, "o-", color="#1f4ed8", linewidth=2)
    axes[1].set_xlabel("compensation step")
    axes[1].set_ylabel("victim mean SINR (dB)")
    axes[1].set_title("Victim link quality", fontsize=10, fontweight="bold")
    axes[1].grid(alpha=0.3)

    axes[2].plot(steps, overload, "o-", color="#b7791f", linewidth=2, label="overload index")
    axes[2].axhline(1.0, color="grey", linestyle="--", linewidth=1, label="nominal capacity")
    ax2b = axes[2].twinx()
    ax2b.plot(steps, fairness, "s--", color="#2f855a", linewidth=1.6, label="Jain's fairness")
    ax2b.set_ylabel("Jain's fairness index")
    axes[2].set_xlabel("compensation step")
    axes[2].set_ylabel("neighbour overload index")
    axes[2].set_title("Collateral on neighbours", fontsize=10, fontweight="bold")
    axes[2].grid(alpha=0.3)
    axes[2].legend(loc="upper left", fontsize=8)
    ax2b.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_ladder_summary(df, metric: str = "outage", methods: Optional[Sequence[str]] = None,
                        labels: Optional[Sequence[str]] = None,
                        save_path: Optional[str] = None, dpi: int = 110):
    """Box plot of the ablation ladder on paired seeds."""
    methods = list(methods or ["donothing", "random", "prior", "residual"])
    labels = list(labels or ["Do-nothing", "Random", "Physics prior", "Prior + residual"])
    columns = [f"{m}_{metric}" for m in methods if f"{m}_{metric}" in df.columns]
    labels = [lab for m, lab in zip(methods, labels) if f"{m}_{metric}" in df.columns]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=dpi)
    ax.boxplot([df[c].values for c in columns], tick_labels=labels, showmeans=True)
    ax.set_ylabel({"outage": "victim outage rate (%)",
                   "overload": "neighbour overload index",
                   "fairness": "Jain's fairness index"}.get(metric, metric))
    ax.set_title(f"Ablation ladder, n={len(df)} paired seeds", fontweight="bold")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
