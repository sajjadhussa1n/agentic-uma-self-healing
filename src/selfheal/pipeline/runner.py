"""The end-to-end self-healing pipeline.

Five stages, in the order an operator would experience them::

    build  ->  calibrate COD  ->  inject fault  ->  detect  ->  compensate

The pipeline owns the ordering and the artefacts; every stage delegates to the
module that owns the logic. Two constraints are enforced here rather than left
to the caller, because getting either wrong invalidates the results:

1. **The COD baseline is calibrated on the healthy network, before the fault.**
   Calibrating after the fault would fold the outage into the "normal" range.
2. **Compensation is scoped by what COD detected**, not by ground truth. If the
   detector misses a sector, the controller never gets to compensate for it --
   which is the whole point of running detection and compensation as one loop
   instead of grading them separately.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..coc.controller import MultiOutageController, OutageController, StepRecord
from ..coc.policies import CompensationPolicy, build_policy
from ..cod.detector import CODResult, OutageDetector
from ..config import PipelineConfig
from ..kpi.impact import format_outage_impact_report
from ..network.factory import build_from_config
from ..viz.animation import HealingRecorder
from ..viz.plots import plot_healing_curves, plot_network_state

__all__ = ["PipelineResult", "SelfHealingPipeline"]


@dataclass
class PipelineResult:
    """Everything one run produced -- numbers for the log, paths for the report."""

    network_summary_healthy: Dict[str, Any] = field(default_factory=dict)
    network_summary_outage: Dict[str, Any] = field(default_factory=dict)
    network_summary_healed: Dict[str, Any] = field(default_factory=dict)
    failed_sectors: List[int] = field(default_factory=list)
    detection: Dict[str, Any] = field(default_factory=dict)
    compensation: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: Dict[str, str] = field(default_factory=dict)
    runtime_s: float = 0.0

    def to_json(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.__dict__, fh, indent=2, default=str)
        return path


class SelfHealingPipeline:
    """Build a network, break it, detect the break, and heal it -- with pictures."""

    def __init__(self, cfg: Optional[PipelineConfig] = None,
                 policy: Optional[CompensationPolicy] = None, verbose: bool = True):
        self.cfg = cfg or PipelineConfig()
        self.verbose = verbose
        self.policy = policy or build_policy(self.cfg.policy, self.cfg.model_path,
                                             alpha=self.cfg.coc.alpha,
                                             seed=self.cfg.network.seed)
        self.network = None
        self.detector = OutageDetector(self.cfg.cod)
        self.recorder: Optional[HealingRecorder] = None
        self.before_ues = None
        self.failed_ids: List[int] = []
        self.failed_site_reps: List[int] = []
        self.controller = None
        self.result = PipelineResult()

    # ------------------------------------------------------------------ utils
    def _log(self, message: str = "") -> None:
        if self.verbose:
            print(message)

    def _artifact(self, name: str) -> str:
        os.makedirs(self.cfg.outdir, exist_ok=True)
        return os.path.join(self.cfg.outdir, name)

    # ------------------------------------------------------------- 1. network
    def build(self):
        """Stage 1 -- deploy the tri-sector UMa network and drop the UEs."""
        self._log("=" * 74)
        self._log("STAGE 1  Building 3GPP UMa tri-sector network")
        self._log("=" * 74)
        self.network = build_from_config(self.cfg.network, verbose=self.verbose)
        summary = self.network.summary(self.cfg.coc.coverage_threshold_db)
        self.result.network_summary_healthy = summary
        self._log(f"  Sites: {self.network.num_sites}  |  sectors: {summary['n_sectors']}  |  "
                  f"UEs: {summary['n_ue']}  |  fc: {self.cfg.network.fc_ghz} GHz  |  "
                  f"ISD: {self.network.isd_m:.0f} m")
        self._log(f"  Wrap-around: {'on' if self.network.shifts else 'off'}  |  "
                  f"shadow fading: {'on' if self.network.apply_shadow_fading else 'off'}")
        self._log(f"  Healthy: mean SINR {summary['mean_sinr_db']:.1f} dB, "
                  f"p5 SINR {summary['p5_sinr_db']:.1f} dB, "
                  f"coverage {summary['coverage_pct']:.1f}%, "
                  f"mean throughput {summary['mean_throughput_mbps']:.1f} Mbps")

        if self.cfg.animate:
            self.recorder = HealingRecorder(self.network, self.cfg.viz,
                                            self.cfg.coc.coverage_threshold_db)
            self.recorder.capture("Healthy network", step=0)
        return self.network

    # ----------------------------------------------------------- 2. calibrate
    def calibrate_detector(self):
        """Stage 2 -- record the healthy COD reference (probes + PM counters)."""
        self._log("\n" + "=" * 74)
        self._log("STAGE 2  Calibrating outage detector on the healthy network")
        self._log("=" * 74)
        baseline = self.detector.calibrate(self.network)
        self._log(f"  {self.cfg.cod.n_probes_per_sector} frozen probe points per sector "
                  f"({len(baseline.probes) * self.cfg.cod.n_probes_per_sector} total)")
        self._log(f"  Thresholds: RSRP drop > {self.cfg.cod.rsrp_drop_db} dB  OR  "
                  f"load ratio < {self.cfg.cod.load_drop_ratio}")
        sanity = self.detector.detect(self.network)
        self._log(f"  Sanity check on the healthy network: "
                  f"{len(sanity.suspected_sectors)} false positive(s)")
        return baseline

    # --------------------------------------------------------------- 3. fault
    def inject_outage(self, site_sector: Optional[int] = None, k: Optional[int] = None):
        """Stage 3 -- fail ``k`` whole sites (all three sectors each)."""
        self._log("\n" + "=" * 74)
        self._log("STAGE 3  Injecting site outage(s)")
        self._log("=" * 74)

        k = k if k is not None else self.cfg.n_outages
        self.before_ues = self.network.compute_kpis()      # pre-failure snapshot

        rng = np.random.RandomState(self.cfg.network.seed)
        coords = self.network.site_coords
        if site_sector is not None:
            reps = [site_sector]
            if k > 1:
                extra = [c for c in coords
                         if c != (self.network.sectors[site_sector]["bx"],
                                  self.network.sectors[site_sector]["by"])]
                picks = rng.choice(len(extra), size=k - 1, replace=False)
                reps += [next(i for i, s in enumerate(self.network.sectors)
                              if (s["bx"], s["by"]) == extra[p]) for p in picks]
        else:
            picks = rng.choice(len(coords), size=k, replace=False)
            reps = [next(i for i, s in enumerate(self.network.sectors)
                         if (s["bx"], s["by"]) == coords[p]) for p in picks]

        self.failed_site_reps = reps
        self.failed_ids = []
        for rep in reps:
            ids = self.network.trigger_site_outage(rep)
            self.failed_ids.extend(ids)
            self._log(f"  Site at sector {rep} down -> sectors {ids} inactive")

        summary = self.network.summary(self.cfg.coc.coverage_threshold_db)
        self.result.network_summary_outage = summary
        self.result.failed_sectors = list(self.failed_ids)
        self._log(f"  Post-failure: coverage {summary['coverage_pct']:.1f}% "
                  f"(was {self.result.network_summary_healthy['coverage_pct']:.1f}%), "
                  f"UEs in outage {summary['ues_in_outage']}")
        return self.failed_ids

    # ------------------------------------------------------------- 4. detect
    def detect(self) -> CODResult:
        """Stage 4 -- COD sweep from observable signals, then scored on truth."""
        self._log("\n" + "=" * 74)
        self._log("STAGE 4  COD -- detecting the outage from observable signals")
        self._log("=" * 74)
        t0 = time.time()
        result = self.detector.detect(self.network)
        elapsed = time.time() - t0

        score = result.score_against(self.failed_ids)
        self.result.detection = {"suspected_sectors": result.suspected_sectors,
                                 "sweep_time_s": elapsed, **score}
        self._log(f"  {result.describe()}")
        self._log(f"  Ground truth: {sorted(self.failed_ids)}")
        self._log(f"  Precision {score['precision']:.2f} | recall {score['recall']:.2f} | "
                  f"F1 {score['f1']:.2f} | sweep {elapsed * 1000:.0f} ms")
        return result

    # --------------------------------------------------------- 5. compensate
    def compensate(self, detected_sectors: Optional[Sequence[int]] = None):
        """Stage 5 -- run the compensation policy on what the detector reported."""
        self._log("\n" + "=" * 74)
        self._log(f"STAGE 5  COC -- compensating with policy '{self.policy.label}'")
        self._log("=" * 74)

        detected = set(int(i) for i in (detected_sectors
                                        if detected_sectors is not None else self.failed_ids))
        actionable = sorted(detected & set(self.failed_ids))
        if not actionable:
            self._log("  Detector reported nothing actionable -- no compensation attempted.")
            return []

        # group the detected sectors by site; one controller per failed site
        reps: List[int] = []
        seen = set()
        for sec in actionable:
            key = (self.network.sectors[sec]["bx"], self.network.sectors[sec]["by"])
            if key not in seen:
                seen.add(key)
                reps.append(sec)

        victim_idx: List[int] = []
        if len(reps) == 1:
            self.controller = OutageController.for_failed_site(
                self.network, reps[0], self.before_ues, self.policy, self.cfg.coc,
                failed_ids=[s for s in actionable
                            if (self.network.sectors[s]["bx"], self.network.sectors[s]["by"])
                            == (self.network.sectors[reps[0]]["bx"],
                                self.network.sectors[reps[0]]["by"])])
            scope = self.controller.scope
            victim_idx = scope.victim_idx
            self._log(f"  Victims: {scope.baseline_report.num_victims} UEs  |  "
                      f"controllable sectors: {len(scope.neighbor_ids)}  |  "
                      f"budget: {self.cfg.coc.max_steps} steps")
            self._log(f"  Just after failure: "
                      f"victim outage {scope.baseline_report.victim_outage_rate_pct:.1f}%, "
                      f"victim SINR {scope.baseline_report.victim_mean_sinr_after_db:.1f} dB")
            if self.recorder is not None:
                self.recorder.capture("Outage injected", report=scope.baseline_report,
                                      victim_idx=victim_idx,
                                      highlight=scope.neighbor_ids, step=0)

            def on_step(record: StepRecord) -> None:
                self._log("  " + record.summary())
                if self.recorder is not None:
                    self.recorder.capture(f"COC step {record.step}", record=record,
                                          victim_idx=victim_idx,
                                          highlight=scope.neighbor_ids, step=record.step)

            self.controller.run(on_step=on_step)
            summary = self.controller.summary()
            history = [rec.__dict__ for rec in self.controller.history]
        else:
            self.controller = MultiOutageController(
                self.network, reps, self.before_ues, lambda: self.policy, self.cfg.coc)
            victim_idx = sorted({i for c in self.controller.controllers
                                 for i in c.scope.victim_idx})
            self._log(f"  {len(reps)} simultaneous outages, one independent controller each")
            self._log(f"  Contested sectors (claimed by >1 controller): "
                      f"{self.controller.contested_sectors}")
            if self.recorder is not None:
                self.recorder.capture("Outages injected", victim_idx=victim_idx, step=0)

            def on_multi_step(step: int, records: List[StepRecord]) -> None:
                worst = max(r.victim_outage_rate_pct for r in records)
                self._log(f"  step {step:>2}: worst-outage victim rate {worst:5.1f}%  "
                          f"({len(records)} controllers active)")
                if self.recorder is not None:
                    self.recorder.capture(f"COC step {step}", record=records[0],
                                          victim_idx=victim_idx, step=step)

            self.controller.run(on_step=on_multi_step)
            summary = self.controller.summary()
            history = [rec.__dict__ for c in self.controller.controllers for rec in c.history]

        self.result.compensation = summary
        self.result.history = history
        self.result.network_summary_healed = self.network.summary(
            self.cfg.coc.coverage_threshold_db)
        self._report_outcome(summary)
        return history

    def _report_outcome(self, summary: Dict[str, Any]) -> None:
        self._log("\n" + "-" * 74)
        if "improvement_pp" in summary:
            self._log(f"  Victim outage rate: {summary['victim_outage_before_pct']:.1f}% -> "
                      f"{summary['victim_outage_after_pct']:.1f}%  "
                      f"({summary['improvement_pp']:+.1f} pp)")
            self._log(f"  Victim mean SINR:   {summary['victim_sinr_before_db']:.1f} dB -> "
                      f"{summary['victim_sinr_after_db']:.1f} dB")
            self._log(f"  Neighbour overload: {summary['overload_before']:.2f} -> "
                      f"{summary['overload_after']:.2f}   |   "
                      f"fairness {summary['fairness_before']:.3f} -> "
                      f"{summary['fairness_after']:.3f}")
            self._log(f"  Steps used: {summary['steps_used']}  |  "
                      f"solved: {summary['solved']}")
        else:
            self._log(f"  K={summary['k_outages']} outages, "
                      f"{summary['n_contested_sectors']} contested sectors")
            self._log(f"  Mean victim outage: "
                      f"{summary['mean_victim_outage_before_pct']:.1f}% -> "
                      f"{summary['mean_victim_outage_after_pct']:.1f}%")
        healthy = self.result.network_summary_healthy["coverage_pct"]
        broken = self.result.network_summary_outage["coverage_pct"]
        healed = self.result.network_summary_healed["coverage_pct"]
        self._log(f"  Network coverage: {healthy:.1f}% (healthy) -> {broken:.1f}% (outage) "
                  f"-> {healed:.1f}% (healed)")

    # ------------------------------------------------------------- artefacts
    def render_artifacts(self) -> Dict[str, str]:
        """Write the figures, the animation and the JSON run record."""
        self._log("\n" + "=" * 74)
        self._log("STAGE 6  Rendering figures and animation")
        self._log("=" * 74)
        artifacts: Dict[str, str] = {}

        if self.recorder is not None and self.recorder.frames:
            gif = self.recorder.save(self._artifact("healing_animation.gif"))
            if gif:
                artifacts["animation"] = gif
                self._log(f"  animation      -> {gif} ({len(self.recorder.frames)} frames)")

        state_png = self._artifact("network_state_healed.png")
        victim_idx = getattr(getattr(self.controller, "scope", None), "victim_idx", None)
        plot_network_state(self.network, title="After compensation", cfg=self.cfg.viz,
                           coverage_threshold_db=self.cfg.coc.coverage_threshold_db,
                           victim_idx=victim_idx, save_path=state_png)
        artifacts["network_state"] = state_png
        self._log(f"  network figure -> {state_png}")

        scope = getattr(self.controller, "scope", None)
        if scope is not None and self.controller.history:
            curves = plot_healing_curves(self.controller.history, scope.baseline_report,
                                         save_path=self._artifact("healing_curves.png"))
            artifacts["healing_curves"] = curves
            self._log(f"  healing curves -> {curves}")

        record = self.result.to_json(self._artifact("run_summary.json"))
        artifacts["summary"] = record
        self._log(f"  run summary    -> {record}")

        self.result.artifacts = artifacts
        return artifacts

    # -------------------------------------------------------------- full run
    def run(self) -> PipelineResult:
        """Execute every stage in order and return the collected result."""
        t0 = time.time()
        self.build()
        self.calibrate_detector()
        self.inject_outage(self.cfg.failed_site, self.cfg.n_outages)
        detection = self.detect()
        self.compensate(detection.suspected_sectors)
        self.render_artifacts()
        self.result.runtime_s = time.time() - t0
        self._log(f"\nPipeline complete in {self.result.runtime_s:.1f} s")
        return self.result

    # ---------------------------------------------------------------- extras
    def impact_report_text(self) -> str:
        """Formatted impact report for the current state (used by the CLI/agent)."""
        scope = getattr(self.controller, "scope", None)
        if scope is None:
            return "No compensation scope -- inject an outage first."
        return format_outage_impact_report(scope.evaluate())
