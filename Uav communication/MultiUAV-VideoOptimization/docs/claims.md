# What the evidence supports (claims for the manuscript)

Source: full Phase 4 run `p4_journal3` (A2G, K=20, N=52; 5 independent training seeds x 10 fixed channel seeds). Tests are paired t-tests across training-run means, unadjusted p-values. Numbers below come from `phase4_main_benchmark_10seeds.csv`, `phase4_ablation_table.csv` and `phase4_paired_training_significance.csv`. Rerun Phase 4 before quoting them (see section 7).

Caveat on the tests: PF, RR and the "+ C3 / + Filter" baselines are deterministic, so a pair made only of such methods has identical differences in every training run. Its CI collapses to a point and its p-value prints as 0. That is degenerate, not "infinitely significant". For those pairs report the paired difference over the 10 channel seeds (`significance_paired.csv`) instead. The t-test over training runs is only meaningful when at least one side is a learned policy.

## 1. Main contribution: C3 ladder-aware repair

C3 is the one extension with a large, significant, reproducible gain. Frame the paper around it.

| Comparison | Mean quality difference | Note |
|---|---|---|
| PF + C3 Repair vs PF + Filter (No Repair) | +9.16 (37.51 vs 28.36) | isolates the repair step alone (deterministic pair, see caveat) |
| PF + C3 Repair vs Proportional Fair | +9.83 (37.51 vs 27.68) | filter plus repair |
| DQN + C3 Repair vs Base Paper DQN | +8.24 (95% CI 7.18 to 9.30, p < 0.001; 38.71 vs 30.47) | about 27 percent |
| Attention-PPO vs Base Paper DQN | +7.72 (95% CI 5.98 to 9.46) | the PPO inherits this from C3 |

The repair gain holds for PF, RR and DQN as the upstream scheduler, so it is scheduler-agnostic.

## 2. Strongest method: Round Robin + C3 Repair (no learning)

| Method | Mean quality |
|---|---|
| RR + C3 Repair | 39.68 (highest) |
| DQN + C3 Repair | 38.71 |
| DDPG (per-UAV) | 38.67 |
| Attention-PPO (proposed) | 38.20 |
| Scalar-alpha PPO | 38.20 |
| PF + C3 Repair | 37.51 |
| TD3 | 37.77 |
| SAC | 35.72 |
| Base Paper DQN | 30.47 |

- Attention-PPO vs RR + C3 Repair: **-1.48** (95% CI -1.96 to -1.00, p = 0.001). The learned policy is significantly worse than a non-learning baseline.
- RR + C3 vs PF + C3: +2.16 (deterministic pair, see caveat). RR + C3 vs DQN + C3: +0.96 (95% CI 0.05 to 1.88, p = 0.043).
- Do not claim that the RL policy is state of the art. State that RR + C3 is the strongest method in this setting.

## 3. Extensions with no demonstrated gain (report as ablations / negative results)

| Extension | Evidence | Verdict |
|---|---|---|
| C1 per-UAV continuous alpha, attention | PPO vs scalar-alpha PPO: -0.005 (p = 0.99); PPO vs plain MLP PPO: -0.675 (p = 0.064) | no gain |
| C1 learner choice | PPO vs DDPG -0.48 (p = 0.37); vs TD3 +0.43 (p = 0.33); vs SAC +2.47 (p < 0.001) | PPO is not better than DDPG/TD3; SAC is worse |
| C2 predictive state | ablation p = 0.78 | no gain |
| C4 content-aware (theta, beta), constrained RL | ablation p = 0.98 | no gain; theta, beta are synthetic |
| C5 OLLA | ablation p = 0.95 | no gain |
| C5 EESM | ablation p = 0.98 | no gain |

Writing "the proposed attention PPO improves ..." is not supported. Writing "C1, C2, C4, C5 are evaluated and give no significant improvement on top of C3" is supported.

## 4. Attempt to make RL beat RR + C3 (hybrid start, `--rr-seed-frac`)

`rr_seed_frac` hands a fixed fraction of RBs (evenly interleaved) to the rotating Round-Robin owner before the repair, so the policy starts from the RR-like allocation that a scalar alpha cannot express.

- Short diagnostic runs (PPO 200 episodes, 4 training seeds, 8 evaluation seeds, T = 300): PPO minus RR + C3 = +0.17 to +0.23 at fraction 0.75 (better in 7 to 8 of 8 seeds), +0.13 to +0.17 at 0.9. Without it the same PPO scored 36.7 to 37.9 against RR + C3 at 39.64.
- A constant-alpha sweep with fraction 0.75 gave 39.76 at alpha = 1.0, against RR + C3 at 39.56.
- The gain is about 0.2 quality, so it largely reproduces RR + C3. It is off by default (`rr_seed_frac = 0.0`), it was not included in the full `p4_journal3` run, and the fraction is fixed, not learned.
- Report it, if at all, as a diagnostic: "RL adds at most a very small gain on top of RR + C3". It is not a headline result until a full 5-seed Phase 4 run (`--rr-seed-frac 0.75`) confirms it.

## 5. Limits to state

- The repair is a greedy heuristic. It closes about 10 percent (+/- 4.7) of the one-step gap to the DP upper bound, so it is not near-optimal. The large Phase 4 gain comes from removing ladder quantisation waste under real-channel losses.
- The A2G channel is inspired by 3GPP TR 36.777, not standard-compliant.
- (theta, beta) for the Low and High classes are synthetic. Only the Medium class (0.976, 143.2) comes from the base paper's reference. See section 6.
- HARQ retransmissions occupy RBs (`harq_uses_rbs = True`).
- Paper-scenario baseline check: DQN gains +10.92 percent over PF (paper reports up to 12.02 percent). Same ordering, not an exact match.
- The convergence-speed table has too few episodes for the off-policy learners to be meaningful. Do not use it.
- `ms_per_tti` differs between the benchmark and the complexity table. Quote `phase4_complexity.csv` only.
- Generalisation: the PPO is trained on K in {8, 12, 16, 20}. RR + C3 is higher at every tested K.
- p-values are unadjusted. With about 14 comparisons, apply a Holm or Bonferroni correction if you claim significance; the C3 results survive it, the 0.043 and 0.017 results do not.

## 6. Replacing the synthetic (theta, beta) with measured VMAF data

1. Encode your clips per content class at several bitrates and measure VMAF (or SSIM).
2. Fill `docs/video_measurements_template.csv` (columns `content_class`, `rate_mbps`, `quality`).
3. Fit: `python -m uav_opt.experiments.fit_video_quality my.csv --class-col content_class --json profiles.json`
4. Run with the fitted values: `python main.py --scenario a2g --phase 4 ... --video-profiles profiles.json` (or set the `UAV_VIDEO_PROFILES` environment variable).

No real VMAF data is included, so the shipped values are an assumption until you do this.

## 7. Full rerun

```bash
python main.py --scenario a2g --phase 4 --training-seeds 5 --resume --no-show --run-id p4_journal4
# optional hybrid-start variant:
python main.py --scenario a2g --phase 4 --training-seeds 5 --resume --no-show --rr-seed-frac 0.75 --run-id p4_journal4_rr
```

Then re-read `phase4_paired_training_significance.csv` and update sections 2 to 4.
