# C1, C2 and C4 changes

## Implementation

- C1 uses a shared attention policy with continuous per-UAV priorities. A bounded fairness prior initializes the per-UAV exponent around proportional fairness. Relative rate normalization makes the learned exponent adjustment independent of the rate unit. PPO now discounts rewards and bootstraps using the number of TTIs covered by each action. Episodes end with zero bootstrap value.
- C2 defaults to a lightweight LSTM using CQI mean, change, spread, quantiles, geometry and delay. A separate calibration episode determines how much of each forecast correction to retain relative to persistence. Validation uses another episode.
- C4 uses visible content parameters and a quality-deficit boost based on the previous bitrate window. The default quality target is 2.0 on the synthetic log-quality scale. The target is soft and can be changed in `SimConfig`. The included content profiles remain synthetic.

## Verification

From the `MultiUAV-VideoOptimization` directory, with the project environment installed:

```powershell
py -m uv run python -m unittest -v test_c124_changes
py -m uv run python -m uav_opt.experiments.c124_eval --training-seeds 5 --episodes 80 --steps 120 --channel-seeds 5 --output results/c124_full
```

The second command trains each ablation separately on the same training seeds and evaluates on matched channel and true-content traces. It saves raw metrics, predictor metrics, means and paired differences. Positive quality and fairness differences favor the full model. Negative outage and shortfall differences favor it. Training-seed variability is reported in `paired_differences.csv`.

The default evaluation uses dynamic synthetic content. Results depend on the channel and content assumptions. Use fresh channel seeds and more training runs before making publication claims. `--channel-start` changes the first evaluation seed. The C4 ablation hides content parameters while retaining the common quality penalty, so it isolates content awareness rather than removing every constraint.

## Preliminary results

`results/c124_prior_validation` contains the latest run with 3 training seeds, 30 episodes per policy, 80 TTIs per episode and 4 matched channel seeds. The full policy is compared with independently retrained ablations.

| Comparison | Full minus ablation |
| --- | --- |
| C1 vs scalar PPO | p5 quality +0.0461, outage -0.85 percentage points, mean quality -0.0009 |
| C2 vs no predictor | mean quality +0.0054, outage -0.67 percentage points |
| C4 vs no content awareness | mean quality +0.0088, p5 quality +0.0415, outage +0.22 percentage points |

The LSTM's held-out mean CQI MAE across training seeds was 0.7679, compared with 0.8034 for persistence. These short experiments show trade-offs and do not establish statistical significance or a universal improvement. Earlier experiments in `results/c124_check`, `results/c124_validation` and `results/c124_lstm_validation` used earlier configurations and should not be combined with the latest run.
