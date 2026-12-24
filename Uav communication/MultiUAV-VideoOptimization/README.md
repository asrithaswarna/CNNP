# Multi-UAV Video Uplink: Ladder-Aware Repair for Radio Resource Management

For the updated C1, C2 and C4 implementation and matched evaluation commands, see [C1, C2 and C4 changes](docs/c124_changes.md). The historical results below predate these changes.

Implementation, reproduction and extension of Mao, Wu and Shen, *"Learning-Based Radio Resource Management and Bitrate Adaptation for Multi-UAV Video Surveillance over Low-Altitude Wireless Networks"* (IEEE JSTSP, 2026; `Basepaper.pdf`).

**Main finding.** A scheduler-agnostic *ladder-aware repair step* (C3) recovers quantization waste at the base station. It improves video quality by 16 to 31 percent over PF, Round Robin and the paper's DQN on a 3GPP air-to-ground channel, and cuts outage from 67 - 82 percent to 18 - 34 percent. A learned fairness exponent adds only about 1 percent on top. Per-UAV attention-PPO (C1) and the LSTM channel predictor (C2) did not help and are reported as negative results.

**What the paper can claim.** See [`docs/claims.md`](docs/claims.md). In the full 5-training-seed run `p4_journal3`, C3 is the main contribution (+9.2 quality over filter-only, +8.2 for DQN + C3 over the base DQN). RR + C3 Repair is the strongest method (39.68) and the attention-PPO is 1.48 below it (p = 0.001). C1, C2, C4 and C5 show no significant gain as ablations.

## 1. Project layout

```text
main.py                         CLI entry point (phases 0-5)
test_simulation.py              28 pytest tests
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
python -m pytest -q            # expect: 28 passed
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
- Quality uses `theta * log10(beta * R)`. The base paper writes `log` without stating the base; this is an assumption, so state it and keep `theta` consistent.
- The online repair is a greedy heuristic, not an exact Lagrangian or knapsack solver. DP and Lagrangian bounds are offline and valid only on the error-free channel.
- The outage constraint (C4) is enforced by a soft penalty with projected dual ascent. The target is not guaranteed to be met, so report the achieved outage next to the target.
- The A2G channel is inspired by 3GPP TR 36.777 (approximate LoS probability and NLoS path loss, 2 dB CQI ladder, `mobility_time_scale`). Do not call it a standard-compliant implementation.
- The recorded tables in section 4 predate the changes in section 6 and are stale until Phase 4 is rerun.

## 6. Changes after the extension review

- Fairness baselines: `PF + Filter (No Repair)` and `RR + Filter (No Repair)` apply the same variance filter and distance boost as C3 with repair off, so `PF/RR + C3 Repair` minus these rows is the repair gain alone.
- All learners (PPO, SAC, TD3, DDPG) now share one per-UAV reward (gain over a static-alpha PF reference, with fairness, outage and shortfall terms), the same projected dual ascent for `lambda_outage` and `lambda_quality` (`shortfall_target`), and the same (K, N) domain randomization. DDPG is trained and evaluated in Phase 4.
- The policy std is now state- and UAV-dependent (`log_std_head`) instead of a single shared `log_std`.
- `--rl-algo {ppo,sac,td3,ddpg}` selects the learner in `main.py`.
- Removed dead code (`RunningNorm`, `ppo_reward_norm`).
- A fast Phase 4 check (1 training run, 10 episodes) shows repair as the main gain (PF + C3 Repair vs PF + Filter (No Repair): +8.2, p < 0.001). Per-UAV PPO does not beat DQN + C3 or scalar-alpha PPO in that run. Treat C1/C2 as unproven until the full run (`--training-seeds 5`, no `--fast`).
- Diagnosis of the learned-alpha regression (full run `p4_journal2`: PPO 38.8 vs PF + C3 Repair 40.4). A constant-alpha sweep with the same inner layer peaks at alpha = 0.5 (41.4) and falls off on both sides, so the policy sat on the wrong side of the optimum. Training showed `lambda_outage` rising to about 2.4 and alpha to about 1.8. Reason: the outage target (10%) was below the outage the static-alpha reference itself reaches (about 30%), so the constraint was infeasible and the multiplier traded quality for outage that no alpha can remove.
- Fixes: (1) `update_duals` now uses `max(outage_target, reference_outage)` as the set point, in PPO and in SAC/TD3/DDPG; (2) defaults changed to `ppo_fairness_bonus = 1.0`, `ppo_entropy_coef = 0.003`, `ppo_outage_penalty = 0.2`. In 300-episode single-seed checks (4 evaluation seeds) this gave 40.0 to 41.4 quality instead of 38.8. These are short diagnostic runs, so only the full rerun counts.
- Phase 4 now trains its learners in parallel processes (`--workers`, default cores - 2) with identical numbers to the sequential run, and writes `phase4_complexity.csv`, `phase4_training_histories.csv` and `fig_phase4_*.png`. Regenerate figures from saved CSVs with `python -m uav_opt.experiments.phase4_figures <run_dir>`.
- The generalization table now includes PF, RR, PF/RR/DQN + C3 Repair and the base DQN at every test K (8 to 40). The PPO is trained on randomized K in {8, 12, 16, 20}; K >= 24 is outside its training range.
- `results/p4_journal2` was produced before these fixes. Rerun Phase 4 before using any number in the paper.
- Step 1 (baseline check, 2026-12-18, `--scenario paper --phase 1`, 2000 x 2000 DQN, 10 seeds): DQN 43.13 +/- 0.12 > PF 38.89 > RR 36.81 > Best-CQI 18.93. All four acceptance checks pass (ordering, Best-CQI highest sum-rate and lowest quality). DQN gain over PF is +10.92%; the base paper reports "up to 12.02%". Same direction and similar size, not an exact numerical match, because the paper does not publish its random seeds or network details.
- Step 2 (HARQ): retransmissions now occupy RBs. Each retransmission re-uses its block's original RB count, taken from the band at the TTI it is due, and every scheduler sees the narrower band. `harq_uses_rbs=False` restores the old free-retransmission behaviour. Quick check (K=20, 3 seeds, 300 TTIs, PF / RR / PF+C3 / RR+C3): HARQ off 30.4 / 32.0 / 39.6 / 39.6; free HARQ 30.9 / 33.4 / 40.9 / 40.8; HARQ using RBs 26.9 / 32.5 / 37.5 / 39.8. Free HARQ was optimistic. Rerun Phase 4 before quoting numbers.
- Step 3 (C4 data): the base paper takes theta=0.976 and beta=143.2 from its reference [40] and gives no dataset; the Low/High classes are synthetic. `python -m uav_opt.experiments.fit_video_quality measurements.csv` fits (theta, beta) per scene class from real rate-quality measurements (columns `class`, `rate_mbps`, `quality`) and prints a replacement `VIDEO_COMPLEXITY_PROFILES`. It has not been run on real footage; until then the profiles remain a stated assumption.
- Step 7 (C3 vs the exact bound): `python -m uav_opt.experiments.sensitivity gap` (K=6, N=18, error-free channel, 5 seeds): greedy 13.704, repair 13.708, DP upper bound 13.741, Lagrangian bound 13.841. Repair closes 10.4 +/- 4.7% of the greedy-to-DP gap. That is small in absolute terms (0.04 quality), so the large gains in Phase 4 come from the ladder-aware filter and repair under real-channel losses, not from approaching the one-step optimum. Do not describe the repair as near-optimal.
- Step 1 (baseline check): `python main.py --scenario paper --phase 1` now writes `paper_acceptance.json` and prints the DQN gain over PF next to the base paper's reported 12.02%. The frozen run `results/paper_frozen` gives +10.92% (ordering DQN > PF > RR > Best-CQI holds), so it is within 3 pp of the paper.
- Step 2 (HARQ): retransmissions now occupy resource blocks (`harq_uses_rbs`, default True) for every scheduler alike, so quality with HARQ is no longer optimistic.
- Step 3 (video model): `python -m uav_opt.experiments.fit_video_quality measurements.csv --class-col content_class` fits (theta, beta) per content class from measured VMAF/SSIM data and prints a ready-to-paste `VIDEO_COMPLEXITY_PROFILES`. The shipped values are still synthetic until you run it on your own measurements.
- Step 7 (C3 evidence): `python -m uav_opt.experiments.sensitivity gap` compares the repair step with the DP and Lagrangian upper bounds on the error-free channel. The repair closes about 10% of the one-step gap between greedy and the DP bound (4.7% CI), so it is a good heuristic, not an optimal solver.
- Steps 10/11 (long runs): `--resume` saves each trained model to `<run>/ckpt/` as it finishes, and a rerun with the same `--run-id` skips saved models. A changed config refuses to reuse the checkpoints.
- Recommended full run: `python main.py --scenario a2g --phase 4 --training-seeds 5 --resume --no-show --run-id p4_journal3`.
- Paired table: Phase 4 now also tests Attention-PPO against RR + C3 Repair, and RR + C3 Repair against PF + C3 Repair and DQN + C3 Repair. It also tests Attention-PPO against scalar-alpha PPO, plain MLP PPO, DDPG, SAC and TD3, and DDPG against RR + C3 Repair. Pairs between two deterministic methods (e.g. RR + C3 vs PF + C3) have a degenerate interval over training runs; use `significance_paired.csv` (over channel seeds) for those.
- Hybrid start `--rr-seed-frac F` (default 0 = off): a fraction F of RBs goes to the rotating Round-Robin owner before the repair, in the learned and DQN + C3 policies. In short diagnostic runs, PPO with F = 0.75 matched RR + C3 within +0.2 quality. It has not been run in a full Phase 4 and is not part of `p4_journal3`.
- Measured video model: `--video-profiles profiles.json` (output of `fit_video_quality --json`) or the `UAV_VIDEO_PROFILES` environment variable replaces the synthetic (theta, beta). Fill `docs/video_measurements_template.csv` with real VMAF/SSIM data. None is bundled.
