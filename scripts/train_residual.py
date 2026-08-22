#!/usr/bin/env python3
"""Train the residual PPO compensation policy.

    python scripts/train_residual.py --timesteps 25000 --outdir models

The policy learns a bounded correction on top of the physics prior
(``action = clip(prior + alpha * pi(obs), -1, 1)``), so it starts from a
competent controller rather than from noise. Checkpoints are written
periodically and every episode is appended to a CSV as it finishes, so an
interrupted run can be resumed and analysed rather than lost.

Roughly 25k timesteps is enough to see the residual separate from the prior on
the paired ladder; the bottleneck is the channel model, not the network -- each
step recomputes SINR for every UE, so throughput is a few hundred steps/second
on CPU and a GPU buys almost nothing.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src"))

from selfheal.config import COCConfig  # noqa: E402


def build_env(args):
    from stable_baselines3.common.monitor import Monitor

    from selfheal.coc.env import ResidualUmaSelfHealingEnv

    cfg = COCConfig(max_steps=args.max_steps, alpha=args.alpha)
    return Monitor(ResidualUmaSelfHealingEnv(num_cells=args.sites * 3, num_ue=args.ue,
                                             coc_cfg=cfg, alpha=args.alpha))


class ProgressCallback:
    """Created inside main so stable-baselines3 stays an optional import."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timesteps", type=int, default=25_000)
    parser.add_argument("--sites", type=int, default=19)
    parser.add_argument("--ue", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--outdir", default="models")
    parser.add_argument("--resume", default=None, help="checkpoint to continue from")
    parser.add_argument("--save-freq", type=int, default=5_000)
    parser.add_argument("--print-freq", type=int, default=1_000)
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

    os.makedirs(args.outdir, exist_ok=True)
    history_path = os.path.join(args.outdir, "training_history.csv")

    class Progress(BaseCallback):
        """Per-episode logging that survives an interrupted run."""

        def __init__(self, total_steps: int, path: str, print_freq: int):
            super().__init__(verbose=0)
            self.total_steps, self.path, self.print_freq = total_steps, path, print_freq
            self.rewards, self.outages = [], []
            self.start = None
            self._initialised = os.path.exists(path)

        def _on_training_start(self) -> None:
            self.start = time.time()
            if not self._initialised:
                with open(self.path, "w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow(["timestep", "episode_reward", "victim_outage_pct"])
                self._initialised = True

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                if "episode" in info:
                    reward = info["episode"]["r"]
                    report = info.get("report")
                    outage = getattr(report, "victim_outage_rate_pct", np.nan)
                    self.rewards.append(reward)
                    self.outages.append(outage)
                    with open(self.path, "a", newline="", encoding="utf-8") as fh:
                        csv.writer(fh).writerow([self.num_timesteps, reward, outage])
            if self.num_timesteps % self.print_freq == 0:
                elapsed = time.time() - self.start
                rate = self.num_timesteps / elapsed if elapsed else 0.0
                eta = (self.total_steps - self.num_timesteps) / rate / 60 if rate else float("nan")
                print(f"[{self.num_timesteps:>6}/{self.total_steps}] "
                      f"{elapsed:6.0f}s | {rate:5.1f} steps/s | ETA {eta:5.1f} min | "
                      f"episodes={len(self.rewards)} | "
                      f"recent30 reward={np.mean(self.rewards[-30:]):.2f} "
                      f"outage={np.nanmean(self.outages[-30:]):.1f}%")
            return True

    env = build_env(args)
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
        print(f"Resumed from {args.resume} at {model.num_timesteps} timesteps")
    else:
        model = PPO("MlpPolicy", env, verbose=0, n_steps=256, batch_size=64, n_epochs=10,
                    learning_rate=3e-4, gamma=0.99, ent_coef=0.01, device="cpu")

    callbacks = CallbackList([
        Progress(args.timesteps, history_path, args.print_freq),
        CheckpointCallback(save_freq=args.save_freq, save_path=args.outdir,
                           name_prefix="ppo_residual"),
    ])

    start = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks,
                reset_num_timesteps=args.resume is None)
    final = os.path.join(args.outdir, "ppo_residual_final")
    model.save(final)
    print(f"\nTrained in {(time.time() - start) / 60:.1f} min -> {final}.zip")
    print(f"Evaluate it with:  python main.py evaluate --model {final}.zip --episodes 30")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
