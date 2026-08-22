"""Agent tool nodes.

Each node is an ordinary Python function over :class:`NetworkState` -- no LLM
inside any of them. The language model's entire job is to route: turn one
sentence into an intent plus typed arguments. Everything after that is the same
deterministic simulator the CLI drives, which is what keeps the agent's answers
reproducible and auditable: the model chooses *which* operation runs, never
*what the numbers are*.

This is also why the nodes return plain formatted strings built from real
report objects rather than asking the model to describe results -- a
hallucinated coverage figure would be indistinguishable from a measured one.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from ..coc.controller import OutageController
from ..coc.policies import build_policy
from ..cod.detector import OutageDetector
from ..config import COCConfig, CODConfig, NetworkConfig
from ..kpi.impact import compute_outage_impact_report, format_outage_impact_report
from ..network.factory import build_from_config
from ..viz.plots import plot_network_state

__all__ = ["NODES", "create_network_node", "status_node", "plot_node", "inject_outage_node",
           "restore_node", "detect_node", "compensate_node", "impact_report_node",
           "unknown_node"]


def _log(state, message: str):
    state["last_response"] = message
    state["history"] = state.get("history", []) + [message]
    return state


def _require_network(state):
    if state.get("network") is None:
        return _log(state, "No network exists yet -- create one first, e.g. "
                           "'create a 19-site UMa network with 500 UEs at 3.5 GHz'.")
    return None


# --------------------------------------------------------------------------
def create_network_node(state):
    """Build a fresh network and calibrate the detector on it while it is healthy."""
    d = state.get("_decision", {})
    requested_cells = (d.get("num_sites") * 3 if d.get("num_sites")
                       else d.get("num_cells") or 57)
    net_cfg = NetworkConfig(
        num_cells=requested_cells,
        num_ue=d.get("num_ue") or 300,
        fc_ghz=d.get("fc_ghz") or 3.5,
        seed=d.get("seed") or 42,
        wraparound=True if d.get("wraparound") is None else d["wraparound"],
        enforce_spec_minimum=True if d.get("enforce_spec_minimum") is None
        else d["enforce_spec_minimum"],
        apply_shadow_fading=True if d.get("shadow_fading") is None else d["shadow_fading"],
    )
    network = build_from_config(net_cfg, verbose=False)

    detector = OutageDetector(CODConfig())
    detector.calibrate(network)          # healthy baseline, captured once, up front

    state["outdir"] = state.get("outdir", "results")
    state["network"] = network
    state["detector"] = detector
    state["before_ues"] = None
    state["failed_sectors"] = []
    state["controllers"] = {}

    s = network.summary()
    return _log(state, f"Created UMa network: {network.num_sites} sites "
                       f"({s['n_sectors']} cells) at {net_cfg.fc_ghz} GHz, {s['n_ue']} UEs, "
                       f"wrap-around={'on' if network.shifts else 'off'}, "
                       f"shadow fading={'on' if network.apply_shadow_fading else 'off'}. "
                       f"Mean SINR={s['mean_sinr_db']:.1f} dB, "
                       f"coverage={s['coverage_pct']:.1f}%. COD baseline calibrated.")


def status_node(state):
    """Report ground-truth KPIs (as opposed to running the detector)."""
    early = _require_network(state)
    if early:
        return early
    net = state["network"]
    s = net.summary()
    return _log(state, f"UMa network: {s['n_sectors']} cells ({s['n_failed']} failed), "
                       f"{s['n_ue']} UEs. Mean SINR={s['mean_sinr_db']:.1f} dB, "
                       f"p5 SINR={s['p5_sinr_db']:.1f} dB, "
                       f"mean throughput={s['mean_throughput_mbps']:.1f} Mbps, "
                       f"coverage={s['coverage_pct']:.1f}%.")


def plot_node(state):
    """Render the three-panel network figure to disk."""
    early = _require_network(state)
    if early:
        return early
    d = state.get("_decision", {})
    title = d.get("title") or "UMa network"
    outdir = state.get("outdir", "results")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "agent_network_state.png")

    controllers = state.get("controllers", {})
    victim_idx = sorted({i for c in controllers.values() for i in c.scope.victim_idx})
    plot_network_state(state["network"], title=title, victim_idx=victim_idx or None,
                       save_path=path)
    state["last_artifacts"] = {**state.get("last_artifacts", {}), "network_state": path}
    return _log(state, f"Plotted the network ('{title}') -> {path}")


def inject_outage_node(state):
    """Fail a sector or a whole site, capturing the pre-failure snapshot once."""
    early = _require_network(state)
    if early:
        return early
    net = state["network"]
    d = state.get("_decision", {})
    sector_id = d.get("failed_sector")
    if sector_id is None:
        sector_id = 0
    outage_type = d.get("outage_type") or "site"

    if state.get("before_ues") is None:
        state["before_ues"] = net.compute_kpis()

    if outage_type == "site":
        failed_ids = net.trigger_site_outage(sector_id)
    else:
        net.trigger_outage(sector_id)
        failed_ids = [sector_id]

    state["failed_sectors"] = sorted(set(state.get("failed_sectors", []) + failed_ids))
    return _log(state, f"Injected {outage_type}-level outage at sector {sector_id} "
                       f"(sectors now down: {failed_ids}). Total failed this session: "
                       f"{state['failed_sectors']}.")


def restore_node(state):
    """Bring sectors back up and drop their compensation controllers."""
    early = _require_network(state)
    if early:
        return early
    net = state["network"]
    d = state.get("_decision", {})
    sector_id = d.get("failed_sector")

    if sector_id is not None:
        restored = (net.restore_site(sector_id) if d.get("outage_type") == "site"
                    else [sector_id])
        if d.get("outage_type") != "site":
            net.restore_sector(sector_id)
        state["failed_sectors"] = [s for s in state.get("failed_sectors", [])
                                   if s not in restored]
        message = f"Restored sectors: {restored}."
    else:
        net.restore_all()
        state["failed_sectors"] = []
        message = "Restored all failed sectors."
    state["controllers"] = {}
    return _log(state, message)


def detect_node(state):
    """Run COD -- the only node allowed to answer 'is anything wrong?'."""
    early = _require_network(state)
    if early:
        return early
    detector = state.get("detector")
    if detector is None:
        detector = OutageDetector(CODConfig())
        detector.calibrate(state["network"])
        state["detector"] = detector

    result = detector.detect(state["network"])
    state["_last_detection"] = result.suspected_sectors
    return _log(state, result.describe())


def impact_report_node(state):
    """Quantify the damage: victim KPIs, absorbing neighbours, fairness."""
    early = _require_network(state)
    if early:
        return early
    before = state.get("before_ues")
    failed = state.get("failed_sectors", [])
    if before is None or not failed:
        return _log(state, "No outage has been injected yet -- nothing to report.")
    net = state["network"]
    report = compute_outage_impact_report(net, before, net.compute_kpis(), failed)
    return _log(state, "Outage impact report:\n" + format_outage_impact_report(report))


def compensate_node(state):
    """Run COC on every failed site, one independent controller each."""
    early = _require_network(state)
    if early:
        return early
    net = state["network"]
    failed = state.get("failed_sectors", [])
    before = state.get("before_ues")
    if not failed or before is None:
        return _log(state, "No outage has been injected yet -- nothing to compensate.")

    d = state.get("_decision", {})
    coc_cfg = COCConfig()
    if d.get("compensation_steps"):
        coc_cfg.max_steps = int(d["compensation_steps"])

    policy = state.get("policy") or build_policy("prior")
    state["policy"] = policy

    # group failed sectors by site; only the sectors actually down are "failed"
    by_site: Dict[Any, List[int]] = {}
    for sec in failed:
        by_site.setdefault((net.sectors[sec]["bx"], net.sectors[sec]["by"]), []).append(sec)

    controllers = state.get("controllers", {})
    summaries = []
    for ids in by_site.values():
        rep = ids[0]
        if rep not in controllers:
            controllers[rep] = OutageController.for_failed_site(
                net, rep, before, policy, coc_cfg, failed_ids=ids)
        controller = controllers[rep]
        before_rate = controller.scope.prev_report.victim_outage_rate_pct
        controller.run()
        final = controller.scope.prev_report
        summaries.append(f"site at sector {rep} (down: {ids}): victim outage "
                         f"{before_rate:.1f}% -> {final.victim_outage_rate_pct:.1f}%, "
                         f"overload={final.neighbor_overload_index:.2f}, "
                         f"fairness={final.jains_fairness_index:.3f}")

    state["controllers"] = controllers
    return _log(state, f"Compensation applied with policy '{policy.label}' "
                       f"({coc_cfg.max_steps} steps, {len(by_site)} outage site(s)): "
                       + "; ".join(summaries) + ".")


def unknown_node(state):
    """Fallback that lists what the agent can actually do."""
    return _log(state, "I can build a UMa network, inject or restore outages, detect "
                       "outages from PM counters, report outage impact, run compensation, "
                       "and plot the network. Try: 'create a 19-site network with 500 UEs', "
                       "'fail the site at sector 12', 'check for outages', 'compensate'.")


#: intent name -> node function. The router's ``intent`` literal is derived from
#: these keys, so adding a capability means adding one entry here.
NODES = {
    "create_network": create_network_node,
    "get_status": status_node,
    "plot_network": plot_node,
    "inject_outage": inject_outage_node,
    "restore_outage": restore_node,
    "detect_outage": detect_node,
    "outage_report": impact_report_node,
    "compensate_outage": compensate_node,
    "unknown": unknown_node,
}
