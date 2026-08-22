"""Paired-seed ablation ladder: do-nothing -> random -> prior -> prior + residual.

Every method runs on the **same seeds**, i.e. the same network realisation, the
same failed site and the same victim set. Episode difficulty in this problem
varies enormously -- a site on the deployment edge with few neighbours is a much
harder rescue than one in the middle -- so unpaired means would mostly measure
which method drew the easier seeds. Pairing cancels that variance, which is why
the comparisons are reported as paired t-tests and Wilcoxon signed-rank tests on
per-seed differences rather than as two independent sample means.

The ``random`` rung matters more than it looks: if random actions score close to
the prior, the action space itself is doing the work and no learning is being
demonstrated.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..coc.controller import OutageController
from ..coc.policies import CompensationPolicy, DoNothingPolicy, PhysicsPriorPolicy, RandomPolicy
from ..coc.scope import find_nearest_neighbor_sites
from ..config import COCConfig, NetworkConfig
from ..network.factory import build_uma_network

__all__ = ["run_episode", "evaluate_ladder", "paired_report", "summarize_ladder",
           "boxplot_stats", "evaluate_multi_outage"]


def _default_policies(seed: int) -> Dict[str, CompensationPolicy]:
    return {"donothing": DoNothingPolicy(),
            "random": RandomPolicy(seed=seed),
            "prior": PhysicsPriorPolicy()}


def run_episode(policy: CompensationPolicy, seed: int, net_cfg: NetworkConfig,
                coc_cfg: COCConfig) -> Dict[str, float]:
    """One outage episode: build from ``seed``, fail a site, run ``policy``."""
    network = build_uma_network(num_cells=net_cfg.num_cells, num_ue=net_cfg.num_ue,
                                fc_ghz=net_cfg.fc_ghz, seed=seed, verbose=False)
    rng = np.random.RandomState(seed)
    coords = network.site_coords
    chosen = coords[int(rng.randint(0, len(coords)))]
    rep = next(i for i, s in enumerate(network.sectors) if (s["bx"], s["by"]) == chosen)

    before_ues = network.compute_kpis()
    failed_ids = network.trigger_site_outage(rep)
    neighbor_ids = find_nearest_neighbor_sites(network, rep, coc_cfg.n_neighbor_sites)

    from ..coc.scope import OutageScope
    scope = OutageScope(network, failed_ids, neighbor_ids, before_ues, coc_cfg)
    controller = OutageController(scope, policy)
    controller.run()

    base, final = scope.baseline_report, scope.prev_report
    return {"baseline": base.victim_outage_rate_pct,
            "outage": final.victim_outage_rate_pct,
            "overload": final.neighbor_overload_index,
            "fairness": final.jains_fairness_index,
            "sinr": final.victim_mean_sinr_after_db,
            "steps": scope.step_count,
            "solved": float(scope.solved)}


def evaluate_ladder(n_episodes: int = 30, seed0: int = 9000,
                    net_cfg: Optional[NetworkConfig] = None,
                    coc_cfg: Optional[COCConfig] = None,
                    policies: Optional[Dict[str, CompensationPolicy]] = None,
                    residual_policy: Optional[CompensationPolicy] = None,
                    progress_every: int = 5, verbose: bool = True) -> pd.DataFrame:
    """Run every rung on paired seeds and return one row per seed."""
    net_cfg = net_cfg or NetworkConfig(num_ue=300)
    coc_cfg = coc_cfg or COCConfig()

    rows: List[Dict[str, float]] = []
    for ep in range(n_episodes):
        seed = seed0 + ep
        row: Dict[str, float] = {"seed": seed}
        rung = dict(policies or _default_policies(seed))
        if residual_policy is not None:
            rung["residual"] = residual_policy

        for name, policy in rung.items():
            out = run_episode(policy, seed, net_cfg, coc_cfg)
            row["baseline"] = out["baseline"]
            for key in ("outage", "overload", "fairness", "sinr", "steps", "solved"):
                row[f"{name}_{key}"] = out[key]
        rows.append(row)
        if verbose and (ep + 1) % progress_every == 0:
            print(f"  ...{ep + 1}/{n_episodes} paired episodes")
    return pd.DataFrame(rows)


def paired_report(df: pd.DataFrame, col_a: str, col_b: str, label_a: str, label_b: str,
                  verbose: bool = True) -> Dict[str, float]:
    """Paired comparison; a positive advantage means ``b`` beats ``a``."""
    from scipy import stats

    diff = df[col_a] - df[col_b]
    _t, p_t = stats.ttest_rel(df[col_a], df[col_b])
    try:
        _w, p_w = stats.wilcoxon(df[col_a], df[col_b])
    except ValueError:                     # all differences identical
        p_w = float("nan")
    ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(),
                          scale=stats.sem(diff)) if diff.std() > 0 else (diff.mean(), diff.mean())
    out = {"advantage_pp": float(diff.mean()), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
           "p_ttest": float(p_t), "p_wilcoxon": float(p_w), "wins": int((diff > 0).sum()),
           "n": int(len(diff))}
    if verbose:
        print(f"  {label_b} vs {label_a}: advantage={out['advantage_pp']:+.2f} pp, "
              f"95% CI=[{out['ci_low']:.2f}, {out['ci_high']:.2f}], "
              f"t p={out['p_ttest']:.4f}, Wilcoxon p={out['p_wilcoxon']:.4f}, "
              f"wins {out['wins']}/{out['n']}")
    return out


def boxplot_stats(series, whisker_mult: float = 1.5) -> Dict[str, float]:
    """Exactly what matplotlib's boxplot draws, so tables and figures agree."""
    q1, median, q3 = series.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - whisker_mult * iqr, q3 + whisker_mult * iqr
    inside = series[(series >= lo) & (series <= hi)]
    return {"n": len(series), "mean": float(series.mean()), "std": float(series.std()),
            "min": float(series.min()),
            "whisker_low": float(inside.min() if len(inside) else series.min()),
            "q1": float(q1), "median": float(median), "q3": float(q3),
            "whisker_high": float(inside.max() if len(inside) else series.max()),
            "max": float(series.max()),
            "n_outliers": int(((series < lo) | (series > hi)).sum())}


def summarize_ladder(df: pd.DataFrame, methods: Optional[Sequence[str]] = None,
                     labels: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Print the headline table and the pairwise tests; return the table."""
    methods = [m for m in (methods or ["donothing", "random", "prior", "residual"])
               if f"{m}_outage" in df.columns]
    labels = labels or ["Do-nothing", "Random", "Physics prior", "Prior + residual"]
    labels = [lab for m, lab in zip(["donothing", "random", "prior", "residual"], labels)
              if m in methods]

    print("\n" + "=" * 74)
    print(f"VICTIM OUTAGE RATE -- ABLATION LADDER (n={len(df)} paired seeds)")
    print("=" * 74)
    print(f"  {'Just after failure':<24}{df['baseline'].mean():>8.1f}%")
    table = []
    for method, label in zip(methods, labels):
        stats_row = {"method": method, "label": label,
                     "victim_outage_pct": df[f"{method}_outage"].mean(),
                     "overload": df[f"{method}_overload"].mean(),
                     "fairness": df[f"{method}_fairness"].mean(),
                     "steps": df[f"{method}_steps"].mean(),
                     "solved_pct": 100 * df[f"{method}_solved"].mean()}
        table.append(stats_row)
        print(f"  {label:<24}{stats_row['victim_outage_pct']:>8.1f}%"
              f"   overload {stats_row['overload']:.2f}"
              f"   fairness {stats_row['fairness']:.3f}"
              f"   solved {stats_row['solved_pct']:.0f}%")

    print("\nPairwise comparisons (each rung vs the next):")
    for (m_a, l_a), (m_b, l_b) in zip(zip(methods, labels), zip(methods[1:], labels[1:])):
        paired_report(df, f"{m_a}_outage", f"{m_b}_outage", l_a, l_b)
    if len(methods) > 2:
        print("\nHeadline:")
        paired_report(df, f"{methods[0]}_outage", f"{methods[-1]}_outage",
                      labels[0], labels[-1])
    return pd.DataFrame(table)


def evaluate_multi_outage(policy_factory: Callable[[], CompensationPolicy],
                          n_trials: int = 10, k_outages: int = 2,
                          net_cfg: Optional[NetworkConfig] = None,
                          coc_cfg: Optional[COCConfig] = None,
                          seed0: int = 9000, verbose: bool = True) -> pd.DataFrame:
    """Stress test: K simultaneous site failures, uncoordinated controllers.

    The policy was trained on isolated single outages, so this measures graceful
    degradation rather than trained behaviour. ``n_contested_sectors`` records
    how many sectors two controllers both tried to steer, which is the mechanism
    behind whatever degradation shows up.
    """
    from ..coc.controller import MultiOutageController

    net_cfg = net_cfg or NetworkConfig(num_ue=300)
    coc_cfg = coc_cfg or COCConfig()

    rows = []
    for trial in range(n_trials):
        seed = seed0 + trial
        network = build_uma_network(num_cells=net_cfg.num_cells, num_ue=net_cfg.num_ue,
                                    fc_ghz=net_cfg.fc_ghz, seed=seed, verbose=False)
        before_ues = network.compute_kpis()

        rng = np.random.RandomState(seed)
        coords = network.site_coords
        picks = rng.choice(len(coords), size=k_outages, replace=False)
        reps = [next(i for i, s in enumerate(network.sectors)
                     if (s["bx"], s["by"]) == coords[p]) for p in picks]
        for rep in reps:
            network.trigger_site_outage(rep)

        controller = MultiOutageController(network, reps, before_ues, policy_factory, coc_cfg)
        controller.run()
        summary = controller.summary()
        rows.append({"trial": trial, "seed": seed, "k_outages": k_outages,
                     "n_contested_sectors": summary["n_contested_sectors"],
                     "mean_baseline_rate": summary["mean_victim_outage_before_pct"],
                     "mean_final_rate": summary["mean_victim_outage_after_pct"],
                     "mean_improvement": summary["mean_victim_outage_before_pct"]
                     - summary["mean_victim_outage_after_pct"],
                     "network_overload": summary["network_overload"],
                     "network_fairness": summary["network_fairness"]})
        if verbose and (trial + 1) % 5 == 0:
            print(f"  ...{trial + 1}/{n_trials} trials (K={k_outages})")
    return pd.DataFrame(rows)
