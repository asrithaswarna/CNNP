# Multi-UAV Video Uplink: Ladder-Aware Repair for Radio Resource Management

Implementation, reproduction and extension of Mao, Wu and Shen, *"Learning-Based Radio Resource Management and Bitrate Adaptation for Multi-UAV Video Surveillance over Low-Altitude Wireless Networks"* (IEEE JSTSP, 2026; `Basepaper.pdf`).

**Main finding.** A scheduler-agnostic *ladder-aware repair step* (C3) recovers quantization waste at the base station. It improves video quality by 16 to 31 percent over PF, Round Robin and the paper's DQN on a 3GPP air-to-ground channel, and cuts outage from 67 - 82 percent to 18 - 34 percent. A learned fairness exponent adds only about 1 percent on top. Per-UAV attention-PPO (C1) and the LSTM channel predictor (C2) did not help and are reported as negative results.

## 1. Project layout

```text
main.py                         CLI entry point (phases 0-5)
test_simulation.py              17 pytest tests
requirements.txt                pinned dependencies
docs/assumptions.md             every modelling choice the paper leaves open, with measured sensitivities
uav_opt/
  config.py                     SimConfig (all hyper-parameters)
  channel_paper.py              error-free CQI random walk (paper scenario)
  channel_a2g.py                3GPP UMa-AV A2G channel, delayed noisy CQI (a2g scenario)
  link.py                       MCS / BLER / EESM / OLLA / HARQ
  inner_base.py                 paper inner layer (per-RB weighted argmax)
  inner_c3.py                   C3 repair: slack reclaim, bundling, donor swap (+ DP/Lagrangian bounds)
  schedulers.py                 evaluation loop for every scheduler
  agents/                       dqn.py (paper), ppo.py / sac.py (C1), predictor.py (C2)
  experiments/                  benchmark, scalability, paper_repro, phase4_eval, sensitivity
simulation.py                   thin compatibility shim
```

## 2. Install and test

```bash
pip install -r requirements.txt
python -m pytest -q            # expect: 17 passed
```

## 3. Reproduce the results

| Result | Command | Time |
|---|---|---|
| Paper reproduction (2000 x 2000 DQN, 10 seeds) | `python main.py --scenario paper --phase 1 --run-id phase1_2000 --no-show` | about 45 min |
| Main A2G results | `python main.py --scenario a2g --phase 3 --episodes 1000 --dqn-repair-train --run-id final_a2g --no-show` | about 25 min |
| R_bar floor sensitivity | `python -m uav_opt.experiments.sensitivity floor --scenario paper` | about 1 min |
| HARQ on / off | `python -m uav_opt.experiments.sensitivity harq --scenario a2g` | about 1 min |
| One-step gap to the DP bound | `python -m uav_opt.experiments.sensitivity gap` | seconds |
| Quick smoke test | `python main.py --scenario a2g --phase 3 --fast --no-show` | about 30 s |
| Phase 4 integration run | `python main.py --scenario a2g --phase 4 --fast --no-show --run-id p4_fast` | shortened; one training seed |
| Phase 4 journal evaluation | `python main.py --scenario a2g --phase 4 --training-seeds 5 --no-show --run-id p4_journal` | several hours |

Do not combine `--fast` with `--episodes`: `--fast` overrides it. Results go to `results/<run-id>/` (git-ignored), and `config.json` is written next to every run.

Phase 4 uses 1 independent training run in `--fast` mode and 3 by default otherwise; use `--training-seeds 5` for the recommended journal analysis. Each training run gets a separate seed, while all models are evaluated on the same 10 fixed channel seeds. Confidence intervals in the main and ablation tables are calculated across independent training runs after averaging their channel-seed results. Raw run-level CSVs are retained. The full A2G DQN baseline uses 1,000 episodes x 100 TTIs by default in Phase 4; `--episodes` can override this for controlled experiments. A fast run is only an integration check and should not be used as publication evidence.

The Phase 4 ablations retrain PPO with prediction, repair, content-aware quality, OLLA, or EESM disabled as appropriate. The paired comparison table reports tests across training-run means (unadjusted p-values); with only 3 runs these estimates are preliminary, so prefer 5 or more independent training seeds before making journal claims. Synthetic video-class parameters remain a stated modeling assumption until real footage is fitted.

Evaluation uses 10 fixed channel seeds (42, 101, 202, 303, 404, 505, 606, 707, 808, 909). `significance_paired.csv` gives paired differences with 95 percent intervals over the same seeds.

## 4. Results

The tables below are previously recorded results from earlier runs, not results regenerated under the updated Phase 4 protocol. Rerun Phase 4 after code changes before using any values in a manuscript. The new Phase 4 protocol reports confidence intervals across independent training runs; one-run fast mode has no valid training-seed confidence interval and is for pipeline checking only.

### 4.1 Paper scenario (error-free channel, 2000 x 2000 DQN, 10 seeds)

| Scheduler | Quality | Jain fairness |
|---|---|---|
| Base paper DQN | 43.13 +/- 0.12 | 0.976 |
| PF | 38.89 +/- 0.36 | 0.990 |
| Round Robin | 36.81 +/- 0.23 | 0.974 |
| Best-CQI | 18.93 +/- 0.50 | 0.428 |
| DQN + C3 | 43.36 +/- 0.05 | 0.997 |
| PF + C3 | 44.02 +/- 0.04 | 0.995 |
| RR + C3 | 42.87 +/- 0.05 | 0.992 |

The paper's ordering (DQN > PF > RR > Best-CQI) is reproduced; the DQN gains 10.9 percent over PF. The repair gain is larger when the bitrate ladder is coarse: with a 1 Mbps step, RR rises from 24.8 to 43.1.

### 4.2 A2G scenario (K=20, N=52, delayed noisy CQI, BLER, HARQ, 10 seeds)

| Scheduler | Quality | Outage | BLER | p5 quality |
|---|---|---|---|---|
| PF | 30.89 +/- 0.20 | 82.4% | 5.0% | 0.95 |
| Round Robin | 33.08 +/- 0.52 | 37.2% | 9.2% | 0.74 |
| Base paper DQN | 35.58 +/- 0.33 | 67.1% | 6.1% | 1.05 |
| PF + C3 | 40.39 +/- 0.35 | 33.6% | 9.1% | 1.54 |
| RR + C3 | 40.70 +/- 0.23 | 18.1% | 8.0% | 1.44 |
| **DQN + C3** | **41.17 +/- 0.32** | 27.5% | 7.6% | 1.42 |
| DQN trained with repair + C3 | 40.53 +/- 0.24 | 32.9% | 9.3% | 1.55 |
| Attention-PPO + LSTM (C1-C5) | 39.81 +/- 0.22 | 34.5% | 9.7% | 1.55 |

Repair gain (all p < 0.001): RR +7.6, PF +9.5, DQN +5.6. DQN + C3 beats RR + C3 by 0.47 (95 percent interval 0.36 to 0.57). The DQN was trained at K=20 only: at K=8 it falls below PF (20.3 vs 20.8).

## 5. Known limits (state them in the paper)

- One training seed per learner; the paired tests vary the channel, not the training run.
- HARQ retransmissions use no resource blocks, so quality with HARQ on is optimistic. With HARQ off the repair gain is unchanged (`docs/assumptions.md`, section 4).
- Plain PF depends strongly on `rbar_floor` (section 2 of `docs/assumptions.md`); the repaired schedulers do not.
- Timings (ms per TTI) vary by about 2x between runs on a shared machine; report ratios from the same run.
- The DP bound is loose; the repair closes about 10 percent of the gap to it on small instances.
- Training with the repair inside the DQN loop did not help (40.53 vs 41.17), and the PPO's alpha is identical for near and far UAVs.
