"""Selective model-based compensation prior -- deterministic, no learning.

The prior encodes what a propagation engineer would do, and it is what the RL
policy is a *correction to* rather than a replacement for:

1. **Candidate selection.** Only neighbours whose boresight actually faces the
   hole (``facing > 0.2``) and that have unresolved victims within reach.
2. **Ranking** by ``facing * victim_reach``.
3. **Greedy model check.** For up to ``k_max`` candidates, tentatively retarget
   (tilt toward the unresolved-victim centroid, small power boost), recompute
   the victim state with the *actual* channel model, and keep the change only if
   it genuinely helps. Every other sector gets a zero action: staying quiet is
   staying low-interference.

Step 3 is the part a purely analytic prior misses. Tilting a neighbour toward
the hole also raises the interference it pours into its own served UEs and into
the very victims it is trying to rescue; whether that trade is favourable is not
analytically obvious, so the prior asks the model instead of assuming.

Two details make the check trustworthy:

*Accepted candidates stay applied while the next is evaluated*, so what gets
verified is the combined action that will actually be issued, not a set of
retargets each measured in isolation.

*The acceptance criterion is the reported objective* -- number of victims still
stranded, with mean victim SINR as the tie-break -- rather than mean SINR alone.
Optimising mean SINR alone lets the prior accept a change that lifts the average
while pushing a marginal victim below threshold, which improves the shaping
signal and worsens the metric in the results table.

The network is fully restored before returning; the caller applies the action
for real exactly once.
"""

from __future__ import annotations

import numpy as np

from ..config import UE_HEIGHT_M
from ..physics.antenna import boresight_offset_deg

__all__ = ["physics_prior_action"]

MIN_IMPROVEMENT_DB = 0.1   # keep a retarget only if it buys at least this much


def physics_prior_action(scope, k_max: int = None) -> np.ndarray:
    """Return a normalised action in [-1, 1]^(2N) for the given outage scope."""
    cfg = scope.cfg
    k_max = cfg.prior_k_max if k_max is None else k_max
    net = scope.network
    bs_h, ue_h = net.bs_height_m, UE_HEIGHT_M
    cell_r = net.cell_radius_m

    action = np.zeros(scope.action_dim, dtype=np.float32)
    unresolved = scope.unresolved_victims()
    if not unresolved:
        return action

    cx = float(np.mean([scope.before_ues[i]["x"] for i in unresolved]))
    cy = float(np.mean([scope.before_ues[i]["y"] for i in unresolved]))

    # --- rank candidate sectors ------------------------------------------
    candidates = []
    for idx, sec_id in enumerate(scope.neighbor_ids):
        s = net.sectors[sec_id]
        facing = np.cos(np.radians(boresight_offset_deg(s["az"], cx, cy, s["bx"], s["by"])))
        n_reach = sum(1 for i in unresolved
                      if np.hypot(scope.before_ues[i]["x"] - s["bx"],
                                  scope.before_ues[i]["y"] - s["by"]) <= 1.5 * cell_r)
        reach = n_reach / max(len(unresolved), 1)
        if facing > 0.2 and reach > 0:
            candidates.append((facing * reach, idx, sec_id))
    candidates.sort(reverse=True)

    # --- greedy accept/reject against the channel model -------------------
    # Accepted candidates stay applied while the next one is evaluated, so the
    # check measures the *combined* action rather than each retarget in
    # isolation. Two neighbours that each help alone can interfere with one
    # another once both are steered at the same victims, and an
    # evaluate-then-revert-each loop cannot see that.
    def objective():
        """(outage count, -mean SINR): fewer stranded victims first, then quality."""
        ues = net.compute_kpis()
        still_out = len(scope.unresolved_victims(ues))
        return still_out, -scope.mean_sinr_of(unresolved, ues)

    original = {sec_id: (net.sectors[sec_id]["tilt_deg"], net.sectors[sec_id]["tx_power_dbm"])
                for _s, _i, sec_id in candidates}
    do_nothing_score = objective()
    best_score = do_nothing_score
    kept, accepted = 0, []

    for _score, idx, sec_id in candidates:
        if kept >= k_max:
            break
        s = net.sectors[sec_id]
        d_c = max(np.hypot(cx - s["bx"], cy - s["by"]), 1.0)
        tilt_target = -np.degrees(np.arctan2(bs_h - ue_h, d_c))   # negative == more downtilt
        tilt_delta = float(np.clip(cfg.prior_tilt_gain * (tilt_target - s["tilt_deg"]),
                                   -scope.max_tilt_delta, scope.max_tilt_delta))
        power_delta = float(min(cfg.prior_power_boost_db, scope.max_power_delta_db))

        before = (s["tilt_deg"], s["tx_power_dbm"])
        net.apply_compensation(sec_id, tilt_delta, power_delta)
        new_score = objective()
        improves = (new_score[0] < best_score[0]
                    or (new_score[0] == best_score[0]
                        and new_score[1] < best_score[1] - MIN_IMPROVEMENT_DB))
        if improves:
            best_score = new_score
            kept += 1
            accepted.append((idx, tilt_delta, power_delta))
        else:
            s["tilt_deg"], s["tx_power_dbm"] = before        # roll this one back only

    # --- restore the network; the caller applies the action for real --------
    for sec_id, (tilt, power) in original.items():
        net.sectors[sec_id]["tilt_deg"] = tilt
        net.sectors[sec_id]["tx_power_dbm"] = power

    # Final guard: never act unless the accepted set beats doing nothing on the
    # objective. Without it the prior can spend actuator budget on a change that
    # raises mean victim SINR while pushing a marginal victim below threshold --
    # i.e. it improves the shaping signal and worsens the metric being reported.
    if not accepted or best_score >= do_nothing_score:
        return action
    for idx, tilt_delta, power_delta in accepted:
        action[idx * 2] = np.clip(tilt_delta / scope.max_tilt_delta, -1, 1)
        action[idx * 2 + 1] = np.clip(power_delta / scope.max_power_delta_db, -1, 1)
    return action
