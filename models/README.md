# Trained policies

Drop residual PPO checkpoints here. `.gitignore` excludes `models/*.zip` by default, so
committing one is a deliberate act:

```bash
git add -f models/ppo_residual_final.zip
```

An MlpPolicy checkpoint for this observation/action space is a few MB — comfortably inside
GitHub's 100 MB hard limit and its 50 MB warning, so no Git LFS is needed.

## Producing a checkpoint

```bash
pip install -r requirements-rl.txt
python scripts/train_residual.py --timesteps 25000 --outdir models
```

Roughly 25k timesteps is where the residual starts to separate from the physics prior on the
paired ladder. The bottleneck is the channel model, not the network: every step recomputes
SINR for all UEs against all active sectors, so throughput is a few hundred steps/second on
CPU and a GPU buys almost nothing. Train on CPU.

Training writes:

| File | What it is |
|---|---|
| `ppo_residual_final.zip` | the checkpoint to point `--model` at |
| `ppo_residual_<n>_steps.zip` | periodic checkpoints (`--save-freq`, default 5000) |
| `training_history.csv` | one row per finished episode: timestep, reward, victim outage % |

Episodes are appended to the CSV as they finish rather than at the end, so an interrupted run
is still analysable and `--resume models/ppo_residual_15000_steps.zip` continues from it.

## Using a checkpoint

```bash
python main.py demo     --policy residual --model models/ppo_residual_final.zip
python main.py evaluate --policy residual --model models/ppo_residual_final.zip --episodes 30
python main.py stress   --policy residual --model models/ppo_residual_final.zip --k 3
```

`evaluate` adds the fourth rung to the ablation ladder — the other three run with or without a
checkpoint, so the table is never empty.

## Compatibility

A checkpoint is tied to the observation and action layout it was trained on:

- **action** `2 x n_neighbor_sites x 3` (default 6 sites -> 18 sectors -> 36 dims)
- **observation** `n_sectors x 10 + 3` for the residual env (8 sector features + the prior's
  2-dim proposal per sector, then 3 global features)

Changing `n_neighbor_sites`, or adding a feature in `coc/observation.py`, invalidates existing
checkpoints — SB3 will refuse to load them with a shape mismatch rather than fail quietly.
Retrain after any such change, and note the `alpha` you trained with: `--policy residual` must
run at the same residual authority it learned under (default 0.3).
