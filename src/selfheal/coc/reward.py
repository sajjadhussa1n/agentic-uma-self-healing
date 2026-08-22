"""Reward shaping for the compensation agent.

Potential-based shaping: the step reward is the *difference* of a potential
measured against the just-after-failure baseline. Difference-of-potential
rewards leave the optimal policy unchanged while giving dense per-step
feedback, which matters here because the terminal signal (victims restored or
not) is far too sparse for a 10-step episode with an 18-sector continuous
action space.

The potential trades three things off:

* victim outage rate (the objective),
* victim SINR recovery (dense, moves before the outage rate does),
* Jain's fairness (keeps the fix from being a load dump onto one neighbour).

The overload penalty is applied **only at the terminal step**. Applied per-step
it punished transient overload during an otherwise-correct trajectory, and the
agent learned to do nothing at all -- do-nothing scores a perfect overload
number, which is the classic degenerate optimum of a safety-penalised objective.
"""

from __future__ import annotations

import numpy as np

from ..config import RewardConfig

__all__ = ["potential", "compute_reward"]


def potential(report, baseline_report, cfg: RewardConfig) -> float:
    """Scalar potential of a state, relative to the just-after-failure baseline."""
    outage_term = cfg.w_outage * (baseline_report.victim_outage_rate_pct
                                  - report.victim_outage_rate_pct)
    sinr_term = cfg.w_sinr * (baseline_report.victim_mean_delta_sinr_db
                              - report.victim_mean_delta_sinr_db)
    fairness_term = cfg.w_fairness * (report.jains_fairness_index
                                      - baseline_report.jains_fairness_index)
    return float(outage_term + sinr_term + fairness_term)


def compute_reward(report, prev_report, baseline_report, action, *, is_final_step: bool,
                   cfg: RewardConfig) -> float:
    """Shaped step reward, with the overload penalty charged at episode end."""
    shaping = (potential(report, baseline_report, cfg)
               - potential(prev_report, baseline_report, cfg))
    action_cost = cfg.action_penalty * float(np.sum(np.abs(action)))
    overload_cost = 0.0
    if is_final_step:
        overload_cost = cfg.terminal_overload_penalty * max(
            0.0, report.neighbor_overload_index - 1.0)
    return float(shaping - overload_cost - action_cost)
