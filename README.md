# Agentic Self-Healing RAN — 3GPP UMa Tri-Sector Simulator with COD + Residual-RL COC

[![CI](https://github.com/sajjadhussa1n/agentic-uma-self-healing/actions/workflows/ci.yml/badge.svg)](https://github.com/sajjadhussa1n/agentic-uma-self-healing/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A physics-accurate 5G radio-access-network simulator wired to a **closed self-healing loop**:
detect a cell outage from operator-observable signals, then compensate for it by steering the
electrical tilt and transmit power of neighbouring sectors — with a physics prior doing the
coarse work and a reinforcement-learning residual refining it.

Everything runs on CPU. No trained model, no GPU and no API key are needed to reproduce the
demo below.

```bash
pip install -r requirements.txt
python main.py demo --sites 19 --ue 500 --seed 7
```

![Self-healing animation](assets/healing_animation.gif)

*Left:* network SINR, failed site hatched in red, controllable sectors in blue.
*Centre:* coverage around the failure — victim UEs recover as neighbours re-tilt toward them.
*Right:* the objective, step by step.

Seed 5, site 12: **57.7% → 26.9%** victim outage over 8 compensation steps, using the physics
prior alone (no trained model).

![Compensation trajectory](assets/healing_curves.png)

---

## What this is

Cell outage is the expensive failure mode in a live RAN: a sleeping cell can go unnoticed for
hours while its users silently lose service. The Self-Organizing Network response splits into
two problems — **Cell Outage Detection (COD)** and **Cell Outage Compensation (COC)** — and
this repository implements both against the same simulator, so the compensation is graded on
what the detector actually found rather than on ground truth.

Three parts:

| Layer | What it does | Where |
|---|---|---|
| **Simulator** | TR 38.901 UMa channel, TR 36.942 hexagonal tri-sector deployment with wrap-around, spatially correlated shadowing, per-UE SINR and throughput | `src/selfheal/physics`, `src/selfheal/network` |
| **Self-healing loop** | COD from PM counters and probe RSRP; COC via tilt/power actions from a physics prior + residual PPO policy | `src/selfheal/cod`, `src/selfheal/coc` |
| **Agent** | LangGraph orchestrator turning natural language into simulator operations, with multi-turn state | `src/selfheal/agent` |

---

## Quick start

```bash
# 1. Full pipeline: build -> calibrate COD -> inject outage -> detect -> compensate -> animate
python main.py demo --sites 19 --ue 500 --seed 7 --failed-site 12

# 2. Paired-seed ablation ladder with significance tests
python main.py evaluate --episodes 30

# 3. K simultaneous outages, independent uncoordinated controllers
python main.py stress --k 3 --trials 10

# 4. Natural-language control (rule-based router; no API key required)
python main.py agent --script scripts/demo_session.txt --llm off

# ...or with an LLM router, which handles free-form phrasing
pip install -r requirements-agent.txt
export OPENAI_API_KEY=sk-...
python main.py agent                       # interactive; --llm auto detects the key

# 5. Train the residual policy (needs pip install -r requirements-rl.txt)
python scripts/train_residual.py --timesteps 25000 --outdir models
python main.py demo --policy residual --model models/ppo_residual_final.zip
```

Artefacts land in `results/`: `healing_animation.gif`, `network_state_healed.png`,
`healing_curves.png`, and a `run_summary.json` with every number the run produced.
See `models/README.md` for training, checkpoint compatibility and how the residual rung joins
the evaluation table.

---

## The pipeline

```
   build            calibrate COD        inject fault         detect            compensate
19 sites          20 frozen probes    site outage:        RSRP drop  OR     physics prior
57 sectors    ->  per sector, load -> 3 sectors down  ->  load collapse  -> + residual RL
500 UEs           baseline recorded   victims marked      precision/recall   tilt + power
```

Two orderings are enforced by `SelfHealingPipeline` rather than left to the caller, because
getting either wrong quietly invalidates the results:

1. **The COD baseline is calibrated while the network is healthy.** Calibrate afterwards and
   the outage becomes part of "normal".
2. **Compensation is scoped by what COD reported, not by ground truth.** If the detector
   misses a sector, the controller never gets to fix it. Grading COD and COC separately hides
   exactly the failure that matters operationally.

---

## Design decisions worth defending

**The detector never reads `sector["active"]`.** A detector that consults the fault flag is
circular — it reports what it was told, and any compensation result downstream is
unfalsifiable. COD here sees only two things a real OSS already has: attached-UE counts (a PM
counter) and median RSRP over fixed probe points (the stand-in for MDT/MR reports).
`tests/test_selfheal.py` asserts both the zero-false-positive case on a healthy network and
full recall after a site failure.

**Propagation randomness is frozen at build time.** LOS state and per-site shadow fields are
drawn once and never re-drawn. The compensation loop re-evaluates KPIs after every actuator
change, so re-randomising would drown the agent's reward in fresh noise instead of measuring
the effect of its own action. The same freeze applies to COD probe points — a probe whose
shadowing is redrawn per call measures noise, not tilt.

**Metrics are victim-centric, not network-average.** Fail a whole site in a 57-cell network and
network-average SINR *goes up*, because you removed an interferer. That is not a bug in the
model — it is why network-wide coverage is the wrong objective for self-healing. Everything is
scored on the **victims** (UEs attached to the failed sectors before the failure), with
neighbour overload and Jain's fairness as guards against "solving" the outage by dumping every
victim onto one neighbour.

**RL is a residual, not a replacement.** The applied action is
`clip(prior + alpha·pi(obs), -1, 1)` with `alpha = 0.3`. The policy starts from a competent
controller and learns a bounded correction, which is what keeps early exploration out of the
"detune every neighbour" region of an 18-sector continuous action space. The policy also
*sees* the prior's proposal in its observation — a residual that has to infer what it is
correcting from the effects alone is doing unnecessary work.

**Hardware quantisation lives in the environment, never in the policy.** Tilt commands snap to
0.1°, power to 0.5 dB, clipped to real RET limits (−12°…+2°, 30…49 dBm). The policy keeps a
smooth continuous action space and gradient flow is untouched, while every applied command is
physically realisable.

**The LLM routes; it never computes.** The agent's language model turns one sentence into an
intent plus typed arguments. Every number it reports comes out of the simulator. The failure
mode of an LLM-in-the-loop RAN tool is a confidently wrong KPI, and this structure makes that
impossible by construction. A keyword router (`--llm off`) provides the same graph with no API
key, so the agent demo runs in CI.

---

## Repository layout

```
main.py                      CLI: demo | evaluate | stress | agent
configs/default.yaml         every tunable, mapped 1:1 to the config dataclasses
models/README.md             training, checkpoint compatibility, how to use one
.github/workflows/ci.yml     tests + end-to-end smoke run + lint, on 3.10/3.11/3.12
src/selfheal/
  config.py                  3GPP constants + all run-time dataclasses (audit in one file)
  physics/                   pathloss.py  antenna.py  shadowing.py
  network/                   geometry.py  deployment.py  link.py  network.py  factory.py
  kpi/                       impact.py (victim metrics)  availability.py
  cod/detector.py            probes, dual-criterion detection, precision/recall scoring
  coc/
    scope.py                 OutageScope: one outage + its controllable neighbours
    observation.py           the feature vector, shared by training and deployment
    prior.py                 model-checked physics prior
    reward.py                potential-based shaping
    env.py                   Gymnasium envs (base + residual)
    policies.py              do-nothing | random | prior | residual
    controller.py            deployment-time execution, single and multi-outage
  viz/                       grids.py  plots.py  animation.py
  pipeline/runner.py         the six-stage orchestration
  evaluation/ladder.py       paired ablation + significance tests + stress test
  agent/                     LangGraph state, nodes, orchestrator
scripts/train_residual.py    PPO training with resumable checkpoints
tests/test_selfheal.py       19 invariant tests
```

### `OutageScope`: one abstraction, two execution paths

The training environment and the deployment controller must produce byte-identical
observations, or a checkpoint silently misbehaves in deployment. Rather than rely on
discipline, the reusable part is a first-class object:

```python
UmaSelfHealingEnv  ──wraps──▶  OutageScope  ◀──drives──  OutageController
                                    │
                        observation.py · prior.py · reward.py
```

Multi-outage is then just *K* independent scopes over one shared network — which is exactly
the stress test in `main.py stress`, where two controllers contend for the same neighbour
sectors with no coordination between them.

---

## The ablation ladder

`python main.py evaluate` runs every method on the **same seeds** — the same network, the same
failed site, the same victims. Episode difficulty varies enormously (an edge site with few
usable neighbours is a far harder rescue than a central one), so unpaired means would mostly
measure which method drew the easier seeds. Comparisons are reported as paired t-tests and
Wilcoxon signed-rank tests on per-seed differences, with 95% CIs and a win count.

| Rung | Why it is in the table |
|---|---|
| Do-nothing | what plain reselection onto surviving neighbours already achieves |
| Random | if this scores near the prior, the *action space* is doing the work, not the method |
| Physics prior | deterministic, model-checked, no learning |
| Prior + residual RL | the proposed method (needs a trained checkpoint) |

Reporting the middle two rungs is the only way to show the learned component earns its keep on
top of the physics — which is the first question any reviewer asks.

`python main.py evaluate --episodes 20 --ue 300`, 19 sites / 57 sectors, 8-step budget:

| Method | Victim outage | Overload | Fairness |
|---|---|---|---|
| Just after failure | 43.4% | — | — |
| Do-nothing | 43.4% | 0.48 | 0.784 |
| Random | 35.7% | 0.63 | 0.709 |
| **Physics prior** | **35.5%** | **0.51** | **0.777** |

Prior vs do-nothing: **+7.95 pp**, 95% CI [2.66, 13.24], paired t *p* = 0.005, Wilcoxon
*p* = 0.008.

**Random ties the prior on the headline number, and that is worth reading carefully rather
than hiding.** Random spends its whole budget boosting power on all 18 sectors every step,
which saturates most of them at the 49 dBm limit — brute force that does lift victims out of
outage, at a visibly worse cost: overload 0.63 vs 0.51 and fairness 0.709 vs 0.777. The prior
reaches the same victim recovery by moving at most three sectors. That gap is precisely why
the reward carries an action penalty and a terminal overload penalty, and why the collateral
columns belong in the table: on victim outage alone, "turn everything up" looks like a method.

![Ablation ladder](assets/ladder_outage.png)

The prior also plateaus after two or three steps — once its greedy check stops finding a
single retarget that helps, it correctly stops acting. Closing that gap is the job of the
residual policy, which can propose coordinated multi-sector adjustments the greedy check
would reject one at a time.

---

## Model summary

| Component | Specification |
|---|---|
| Pathloss | TR 38.901 Table 7.4.1-1, UMa LOS/NLOS with breakpoint distance |
| LOS probability | TR 38.901 Table 7.4.2-1 |
| Antenna | TR 38.901 Table 7.3-1 element pattern, 8-element vertical array, 17 dBi composite, 6.5°/65° HPBW |
| Shadow fading | Gudmundson exponential autocorrelation, 50 m decorrelation, σ = 4/6 dB LOS/NLOS |
| Deployment | TR 36.942 4.4.1.1, ISD = 3R, ≥19 sites, six-vector wrap-around |
| Default scenario | 19 sites / 57 sectors, 500 m ISD, 3.5 GHz, 20 MHz, 43 dBm, NF 7 dB |
| Association | max-RSRP; interference = all other active sectors (full-buffer, reuse-1) |
| Action space | `Box(-1, 1)^36` — tilt + power delta for each of 18 sectors |
| Observation | 8 features per sector (+2 prior features for the residual) + 3 global |

The hexagon lattice is 3-coloured so cells partition into trios of mutually adjacent hexagons
with one BS at each shared vertex. That gives ISD = 3R exactly and zero hexagon overlap,
instead of the usual "place BSs on a lattice, draw hexagons around them" which leaves seams at
the sector boundaries. `tests/test_selfheal.py` checks the resulting nearest-site spacing
against the nominal ISD.

---

## Testing

```bash
pip install pytest && python -m pytest tests -q      # 19 passed
ruff check src main.py scripts tests                 # lint
```

The tests target invariants that would corrupt results silently rather than line coverage: the
tilt sign convention (get it backwards and the agent tilts every rescuing sector *away* from
its victims — a mysteriously weak policy, not an error), actuator quantisation and clipping,
frozen-randomness determinism, COD non-circularity, and action-scope containment.

CI runs on every push across Python 3.10/3.11/3.12 and does three things: the test suite, an
**end-to-end pipeline smoke run** that asserts the GIF and the JSON summary were actually
written, and a job that installs *only* `requirements.txt` — so if a core module ever grows a
hidden dependency on torch or langgraph, the build breaks immediately rather than on a
reviewer's laptop.

---

## Extending it

- **A different scenario** — `SCENARIO_DEFAULTS` in `config.py` already carries UMi and RMa
  geometry; the channel model is the piece to swap.
- **A different fault** — `UmaNetwork.trigger_outage` fails one sector rather than a site;
  degraded (not dead) cells are a power/tilt perturbation on the same interface.
- **A different policy** — implement `act(scope) -> action` and register it in
  `coc/policies.py`; the ladder, the pipeline and the agent pick it up unchanged.
- **A different actuator** — the action vector is built in `OutageScope.apply_action`; adding
  e.g. a handover-offset knob is a change in one method plus the observation layout.

## License

MIT.

---

## Provenance

The physics, the detector thresholds and the reward weights come from a research codebase
developed alongside work on DRL-based self-healing RAN. This repository is the productionised
form of it: the three duplicated copies of the pathloss expression collapsed into one
vectorised implementation, the duck-typed fake environment used for multi-outage replaced by
`OutageScope`, notebook-global state replaced by dataclass configuration, and the greedy
prior's accept/reject check corrected to evaluate the combined action rather than each
retarget in isolation (see `coc/prior.py` — the earlier form could accept a set of changes
that was jointly worse than any of them alone).
