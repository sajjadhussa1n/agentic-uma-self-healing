"""Animating the self-healing loop.

A single static "after" figure hides the thing that is actually interesting
about closed-loop compensation: *how* the network gets there. Which neighbours
are recruited first, how the coverage hole shrinks from its edges, whether the
overload index spikes before it settles, and whether the last few steps still
buy anything. The animation makes that trajectory visible in one artefact.

Usage::

    recorder = HealingRecorder(network, cfg=VizConfig())
    recorder.capture("Healthy network")            # before anything happens
    ...inject the outage...
    recorder.capture("Outage injected", victim_idx=scope.victim_idx)
    controller.run(on_step=lambda rec: recorder.capture(
        f"COC step {rec.step}", record=rec, victim_idx=scope.victim_idx))
    recorder.save("results/healing.gif")

Frames are captured as *data*, not as rendered images, so the whole simulation
finishes before any drawing happens and the matplotlib cost is paid once at the
end. The recorder deliberately snapshots ``sector_state`` per frame: the sectors
are mutable and would otherwise all render with their final tilt and power.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, PillowWriter  # noqa: E402

from ..config import VizConfig  # noqa: E402
from .grids import SinrGrid, compute_sinr_grid  # noqa: E402
from .plots import draw_coverage_panel, draw_sinr_panel  # noqa: E402

__all__ = ["Frame", "HealingRecorder"]


@dataclass
class Frame:
    """Everything needed to draw one step of the story, captured at that step."""

    label: str
    grid: SinrGrid
    ue_records: List[dict]
    sector_state: List[dict]
    metrics: Dict[str, Any] = field(default_factory=dict)
    victim_idx: Sequence[int] = ()
    highlight: Sequence[int] = ()
    step: Optional[int] = None
    zoom: Optional[tuple] = None       # (x0, x1, y0, y1) around the failed site


class HealingRecorder:
    """Collects frames during a pipeline run and renders them to GIF or MP4."""

    def __init__(self, network, cfg: Optional[VizConfig] = None,
                 coverage_threshold_db: float = 0.0):
        self.network = network
        self.cfg = cfg or VizConfig()
        self.coverage_threshold_db = coverage_threshold_db
        self.frames: List[Frame] = []

    # ----------------------------------------------------------------- capture
    def capture(self, label: str, *, record=None, report=None, victim_idx=(),
                highlight=(), step: Optional[int] = None) -> Optional[Frame]:
        """Snapshot the network's current state as one animation frame."""
        grid = compute_sinr_grid(self.network, self.cfg.grid_resolution)
        if grid is None:
            return None

        ue_records = self.network.compute_kpis()
        metrics: Dict[str, Any] = {}
        source = record or report
        if source is not None:
            metrics = {
                "victim_outage_rate_pct": getattr(source, "victim_outage_rate_pct", None),
                "neighbor_overload_index": getattr(source, "neighbor_overload_index", None),
                "jains_fairness_index": getattr(source, "jains_fairness_index", None),
            }
        sinrs = np.array([u["sinr_db"] if np.isfinite(u["sinr_db"]) else -30.0
                          for u in ue_records])
        metrics["network_coverage_pct"] = float(
            100 * np.mean(sinrs >= self.coverage_threshold_db))
        if victim_idx:
            v = sinrs[list(victim_idx)]
            metrics.setdefault("victim_outage_rate_pct",
                               float(100 * np.mean(v < self.coverage_threshold_db)))

        frame = Frame(label=label, grid=grid, ue_records=ue_records,
                      sector_state=self.network.sector_state(), metrics=metrics,
                      victim_idx=list(victim_idx), highlight=list(highlight),
                      step=step if step is not None else getattr(record, "step", None),
                      zoom=self._zoom_window(grid))
        self.frames.append(frame)
        return frame

    def _zoom_window(self, grid: SinrGrid) -> Optional[tuple]:
        """Bounding box around the failed site, so the local hole is legible.

        Once frames exist the window is reused unchanged: a zoom that drifts
        between frames makes the healing look like camera movement rather than
        like coverage returning.
        """
        for frame in self.frames:
            if frame.zoom is not None:
                return frame.zoom
        failed = [s for s in self.network.sectors if not s["active"]]
        if not failed:
            return None
        cx = float(np.mean([s["bx"] for s in failed]))
        cy = float(np.mean([s["by"] for s in failed]))
        span = self.network.isd_m * 1.6

        # Keep the window inside the rendered grid: a zoom that runs off the
        # edge pads the panel with blank canvas and shrinks the map.
        x0, x1, y0, y1 = grid.extent
        cx = float(np.clip(cx, x0 + span, x1 - span))
        cy = float(np.clip(cy, y0 + span, y1 - span))
        return (cx - span, cx + span, cy - span, cy + span)

    # ------------------------------------------------------------------ render
    def _draw(self, fig, axes, frame: Frame, history_x, history_y) -> None:
        for ax in axes:
            ax.clear()

        draw_sinr_panel(axes[0], frame.grid, frame.sector_state, self.network.hex_polys,
                        frame.ue_records, self.network.cell_radius_m, self.cfg,
                        victim_idx=frame.victim_idx, highlight=frame.highlight,
                        colorbar=False)
        axes[0].set_title("Network SINR (dB) -- blue arrows = controllable sectors",
                          fontsize=10, fontweight="bold")

        draw_coverage_panel(axes[1], frame.grid, frame.sector_state, self.network.hex_polys,
                            frame.ue_records, self.network.cell_radius_m,
                            self.coverage_threshold_db, highlight=frame.highlight,
                            victim_idx=frame.victim_idx, annotate=False)
        if frame.zoom is not None:
            axes[1].set_xlim(frame.zoom[0], frame.zoom[1])
            axes[1].set_ylim(frame.zoom[2], frame.zoom[3])
            axes[1].set_title("Coverage around the failed site (zoom)",
                              fontsize=10, fontweight="bold")
            handles, labels = axes[1].get_legend_handles_labels()
            if handles:
                axes[1].legend(handles, labels, loc="upper right", fontsize=8,
                               framealpha=0.9)

        ax = axes[2]
        if history_x:
            ax.plot(history_x, history_y, "o-", color="#c0392b", linewidth=2)
            ax.scatter([history_x[-1]], [history_y[-1]], color="#c0392b", s=90, zorder=5)
        ax.set_xlim(-0.6, max(4, len(self.frames) - 2) + 0.6)
        ax.set_ylim(-5, 105)
        ax.set_xlabel("compensation step")
        ax.set_ylabel("victim outage rate (%)")
        ax.set_title("Victims still in outage", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)

        badge = [frame.label]
        for key, fmt in (("victim_outage_rate_pct", "victim outage {:.1f}%"),
                         ("network_coverage_pct", "network coverage {:.1f}%"),
                         ("neighbor_overload_index", "overload {:.2f}"),
                         ("jains_fairness_index", "fairness {:.3f}")):
            value = frame.metrics.get(key)
            if value is not None:
                badge.append(fmt.format(value))
        fig.suptitle("   |   ".join(badge), fontweight="bold", fontsize=12, y=0.99)

    def save(self, path: str, fps: Optional[float] = None,
             hold_last: int = 3) -> Optional[str]:
        """Render every captured frame to ``path`` (``.gif`` or ``.mp4``).

        ``hold_last`` repeats the final frame so the healed state stays on
        screen when the animation loops.
        """
        if not self.frames:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        fps = fps or self.cfg.fps

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=self.cfg.dpi)
        sequence = list(self.frames) + [self.frames[-1]] * max(hold_last, 0)

        writer = (FFMpegWriter(fps=fps) if path.lower().endswith(".mp4")
                  else PillowWriter(fps=fps))
        history_x: List[float] = []
        history_y: List[float] = []
        seen_steps = set()

        with writer.saving(fig, path, dpi=self.cfg.dpi):
            for frame in sequence:
                step = frame.step if frame.step is not None else 0
                value = frame.metrics.get("victim_outage_rate_pct")
                if value is not None and step not in seen_steps:
                    seen_steps.add(step)
                    history_x.append(step)
                    history_y.append(value)
                self._draw(fig, axes, frame, history_x, history_y)
                fig.tight_layout(rect=(0, 0, 1, 0.94))
                writer.grab_frame()
        plt.close(fig)
        return path

    def save_frames(self, directory: str, prefix: str = "frame") -> List[str]:
        """Write every frame as a standalone PNG (handy for slides and papers)."""
        os.makedirs(directory, exist_ok=True)
        paths = []
        history_x: List[float] = []
        history_y: List[float] = []
        for i, frame in enumerate(self.frames):
            fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=self.cfg.dpi)
            step = frame.step if frame.step is not None else 0
            value = frame.metrics.get("victim_outage_rate_pct")
            if value is not None:
                history_x.append(step)
                history_y.append(value)
            self._draw(fig, axes, frame, history_x, history_y)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            out = os.path.join(directory, f"{prefix}_{i:02d}.png")
            fig.savefig(out, bbox_inches="tight")
            plt.close(fig)
            paths.append(out)
        return paths
