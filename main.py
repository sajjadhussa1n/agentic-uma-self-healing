#!/usr/bin/env python3
"""Agentic self-healing RAN -- command-line entry point.

Four commands, each a thin wrapper over the library:

    python main.py demo      # build -> COD -> COC, with figures and an animation
    python main.py evaluate  # paired-seed ablation ladder with significance tests
    python main.py stress    # K simultaneous outages, uncoordinated controllers
    python main.py agent     # natural-language control of the same simulator

Everything runs on CPU with no trained model: the physics prior drives
compensation by default. Point ``--policy residual --model <ckpt>`` at a PPO
checkpoint to run the learned version.

Examples
--------
    python main.py demo --sites 19 --ue 500 --seed 7 --failed-site 12
    python main.py demo --policy residual --model models/ppo_residual.zip
    python main.py evaluate --episodes 30
    python main.py stress --k 2 --trials 10
    python main.py agent --script scripts/demo_session.txt
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from selfheal.config import (  # noqa: E402
    COCConfig,
    CODConfig,
    NetworkConfig,
    PipelineConfig,
    VizConfig,
)
from selfheal.pipeline import SelfHealingPipeline  # noqa: E402


# --------------------------------------------------------------------------
def build_config(args) -> PipelineConfig:
    """Turn CLI arguments into a fully specified :class:`PipelineConfig`."""
    if args.config:
        cfg = PipelineConfig.from_yaml(args.config)
    else:
        cfg = PipelineConfig(
            network=NetworkConfig(num_cells=args.sites * 3, num_ue=args.ue,
                                  fc_ghz=args.fc, seed=args.seed,
                                  apply_shadow_fading=not args.no_shadow_fading),
            cod=CODConfig(),
            coc=COCConfig(max_steps=args.steps, n_neighbor_sites=args.neighbor_sites),
            viz=VizConfig(grid_resolution=args.resolution),
        )
    cfg.outdir = args.outdir
    cfg.policy = args.policy
    cfg.model_path = args.model
    cfg.failed_site = args.failed_site
    cfg.n_outages = getattr(args, "k", 1)
    cfg.animate = not args.no_animation
    return cfg


# --------------------------------------------------------------------------
def cmd_demo(args) -> int:
    """Run the full build -> detect -> compensate pipeline and render artefacts."""
    cfg = build_config(args)
    result = SelfHealingPipeline(cfg).run()

    print("\n" + "=" * 74)
    print("ARTEFACTS")
    print("=" * 74)
    for name, path in result.artifacts.items():
        print(f"  {name:<16} {path}")
    return 0


def cmd_evaluate(args) -> int:
    """Paired-seed ablation ladder over do-nothing / random / prior [/ residual]."""
    from selfheal.coc.policies import build_policy
    from selfheal.evaluation import evaluate_ladder, summarize_ladder
    from selfheal.viz.plots import plot_ladder_summary

    cfg = build_config(args)
    residual = None
    if args.model:
        residual = build_policy("residual", args.model, alpha=cfg.coc.alpha)
        print(f"Residual policy loaded from {args.model}")
    else:
        print("No --model given: evaluating do-nothing / random / physics prior only.")

    print(f"\nRunning {args.episodes} paired episodes "
          f"({3 + int(residual is not None)} methods per seed)...")
    df = evaluate_ladder(n_episodes=args.episodes, net_cfg=cfg.network, coc_cfg=cfg.coc,
                         residual_policy=residual)
    summarize_ladder(df)

    os.makedirs(cfg.outdir, exist_ok=True)
    csv_path = os.path.join(cfg.outdir, f"ladder_n{args.episodes}.csv")
    df.to_csv(csv_path, index=False)
    fig_path = plot_ladder_summary(df, "outage",
                                   save_path=os.path.join(cfg.outdir, "ladder_outage.png"))
    print(f"\n  results  -> {csv_path}\n  box plot -> {fig_path}")
    return 0


def cmd_stress(args) -> int:
    """Multi-outage stress test: K simultaneous failures, no coordination."""
    from selfheal.coc.policies import build_policy
    from selfheal.evaluation import evaluate_multi_outage

    cfg = build_config(args)

    def policy_factory():
        return build_policy(cfg.policy, cfg.model_path, alpha=cfg.coc.alpha)

    print(f"\nMulti-outage stress test: K=1..{args.k}, {args.trials} trials each, "
          f"policy '{cfg.policy}'\n")
    print(f"{'K':<4}{'Baseline%':>12}{'Final%':>10}{'Improve(pp)':>14}"
          f"{'Contested':>12}{'Overload':>11}{'Fairness':>11}")
    os.makedirs(cfg.outdir, exist_ok=True)
    for k in range(1, args.k + 1):
        df = evaluate_multi_outage(policy_factory, n_trials=args.trials, k_outages=k,
                                   net_cfg=cfg.network, coc_cfg=cfg.coc, verbose=False)
        print(f"{k:<4}{df['mean_baseline_rate'].mean():>11.1f}%"
              f"{df['mean_final_rate'].mean():>9.1f}%"
              f"{df['mean_improvement'].mean():>14.2f}"
              f"{df['n_contested_sectors'].mean():>12.1f}"
              f"{df['network_overload'].mean():>11.2f}"
              f"{df['network_fairness'].mean():>11.3f}")
        df.to_csv(os.path.join(cfg.outdir, f"multi_outage_K{k}.csv"), index=False)
    print(f"\n  results -> {cfg.outdir}/multi_outage_K*.csv")
    return 0


def cmd_agent(args) -> int:
    """Drive the simulator in natural language through the LangGraph agent."""
    from selfheal.agent import build_agent

    use_llm = None if args.llm == "auto" else (args.llm == "on")
    app = build_agent(use_llm=use_llm)
    thread = {"configurable": {"thread_id": args.thread}}

    mode = "LLM router" if os.environ.get("OPENAI_API_KEY") and args.llm != "off" \
        else "rule-based router (no API key needed)"
    print(f"Agent ready -- {mode}. Type 'quit' to exit.\n")

    def run(command: str) -> None:
        print(f"> {command}")
        state = app.invoke({"command": command}, config=thread)
        print(f"  {state['last_response']}\n")

    if args.script:
        with open(args.script, "r", encoding="utf-8") as fh:
            commands = [ln.strip() for ln in fh
                        if ln.strip() and not ln.strip().startswith("#")]
        for command in commands:
            run(command)
        return 0

    while True:
        try:
            command = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if command.lower() in {"quit", "exit"}:
            break
        if command:
            state = app.invoke({"command": command}, config=thread)
            print(f"  {state['last_response']}\n")
    return 0


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--sites", type=int, default=19,
                       help="number of tri-sector sites (default 19, the TR 36.942 minimum)")
        p.add_argument("--ue", type=int, default=500, help="number of UEs")
        p.add_argument("--fc", type=float, default=3.5, help="carrier frequency in GHz")
        p.add_argument("--seed", type=int, default=7, help="master random seed")
        p.add_argument("--steps", type=int, default=8, help="max compensation steps")
        p.add_argument("--neighbor-sites", type=int, default=6,
                       help="controllable neighbour sites (x3 sectors each)")
        p.add_argument("--policy", default="prior",
                       choices=["donothing", "random", "prior", "residual"])
        p.add_argument("--model", default=None, help="PPO checkpoint for --policy residual")
        p.add_argument("--outdir", default="results", help="where artefacts are written")
        p.add_argument("--resolution", type=int, default=110, help="SINR grid resolution")
        p.add_argument("--no-shadow-fading", action="store_true")
        p.add_argument("--no-animation", action="store_true")
        p.add_argument("--config", default=None, help="YAML config overriding the flags")
        p.add_argument("--failed-site", type=int, default=None,
                       help="sector id identifying the site to fail (default: random)")

    p_demo = sub.add_parser("demo", help="full build -> COD -> COC pipeline with animation")
    add_common(p_demo)
    p_demo.add_argument("--k", type=int, default=1, help="simultaneous site outages")
    p_demo.set_defaults(func=cmd_demo)

    p_eval = sub.add_parser("evaluate", help="paired-seed ablation ladder")
    add_common(p_eval)
    p_eval.add_argument("--episodes", type=int, default=20)
    p_eval.set_defaults(func=cmd_evaluate)

    p_stress = sub.add_parser("stress", help="multi-outage stress test")
    add_common(p_stress)
    p_stress.add_argument("--k", type=int, default=3, help="max simultaneous outages")
    p_stress.add_argument("--trials", type=int, default=10)
    p_stress.set_defaults(func=cmd_stress)

    p_agent = sub.add_parser("agent", help="natural-language control")
    add_common(p_agent)
    p_agent.add_argument("--script", default=None, help="file of commands, one per line")
    p_agent.add_argument("--thread", default="session-1", help="checkpoint thread id")
    p_agent.add_argument("--llm", default="auto", choices=["auto", "on", "off"])
    p_agent.set_defaults(func=cmd_agent)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
