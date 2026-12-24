"""Matched C1/C2/C4 experiments. Each ablation is trained independently."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from uav_opt.agents.ppo import train_attention_ppo
from uav_opt.agents.predictor import train_cqi_predictor
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.schedulers import evaluate_scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--channel-seeds", type=int, default=5)
    parser.add_argument("--channel-start", type=int, default=700001)
    parser.add_argument("--experimental-c124", action="store_true", help="Enable candidate C1/C2/C4 changes")
    parser.add_argument("--tuned-c124", action="store_true", help="Enable the new candidate calibration profile")
    parser.add_argument("--output", type=Path, default=Path("results/c124_eval"))
    args = parser.parse_args()
    if min(args.training_seeds, args.episodes, args.steps, args.channel_seeds) < 1:
        parser.error("Counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig(ppo_episodes=args.episodes, ppo_episode_steps=args.steps,
                    predictor_type="lstm", content_dynamic=True,
                    ppo_credit="own" if (args.experimental_c124 or args.tuned_c124) else "mixed",
                    predictor_mae_calibration=args.experimental_c124 or args.tuned_c124,
                    content_mission_priority=args.experimental_c124 or args.tuned_c124,
                    ppo_per_uav_retention=0.5 if args.tuned_c124 else 1.0,
                    predictor_guarded_calibration=args.tuned_c124,
                    mission_weight_high=1.4 if args.tuned_c124 else 2.0,
                    mission_weight_low=0.95 if args.tuned_c124 else 0.7)
    variants = {
        "full": cfg,
        "C1_scalar": replace(cfg, ppo_scalar_alpha=True),
        "C2_off": replace(cfg, use_predictor=False),
        "C4_off": replace(cfg, content_aware=False),
    }
    rows, predictor_rows = [], []
    for run in range(args.training_seeds):
        train_seed = 42 + 1009 * run
        predictor, ps = train_cqi_predictor(cfg, seed=train_seed)
        predictor_rows.append({"training_seed": train_seed, "forecast_mae": ps["lstm_mae"],
                               "persistence_mae": ps["persistence_mae"], "gain": str(ps["forecast_gain"])})
        for name, variant in variants.items():
            print(f"Training {name}, seed {train_seed}", flush=True)
            agent, _ = train_attention_ppo(variant, predictor=predictor if variant.use_predictor else None,
                                           seed=train_seed)
            for channel_run in range(args.channel_seeds):
                channel_seed = args.channel_start + channel_run * 101
                # Generate the same true content and channel for all variants.
                ep = LAWNChannelSimulator(cfg).generate(K=cfg.num_uavs, N=cfg.total_rbs,
                                                       T=args.steps, seed=channel_seed)
                res = evaluate_scheduler(ep, "Proposed (C1-C5)", variant, ppo_agent=agent,
                                         predictor=predictor if variant.use_predictor else None)
                w = min(variant.warmup_ttis, max(0, args.steps - 10))
                rows.append({"training_seed": train_seed, "channel_seed": channel_seed, "variant": name,
                             "mean_quality_per_uav": float(np.mean(res["Q_tk"][w:])),
                             "p5_quality": res["p5_quality"], "fairness": res["jains_fi"],
                             "outage_pct": float(np.mean(res["outage_rate"]) * 100),
                             "shortfall": float(np.mean(np.maximum(cfg.min_quality_threshold - res["Q_tk"][w:], 0)))})
        pd.DataFrame(rows).to_csv(args.output / "raw.csv", index=False)
        pd.DataFrame(predictor_rows).to_csv(args.output / "predictor.csv", index=False)
    frame = pd.DataFrame(rows)
    means = frame.groupby(["training_seed", "variant"], as_index=False).mean(numeric_only=True)
    metrics = ["mean_quality_per_uav", "p5_quality", "fairness", "outage_pct", "shortfall"]
    summary = means.groupby("variant")[metrics].mean()
    summary.to_csv(args.output / "summary.csv")
    paired = []
    for name in ("C1_scalar", "C2_off", "C4_off"):
        full = means[means.variant == "full"].set_index("training_seed")[metrics]
        off = means[means.variant == name].set_index("training_seed")[metrics]
        for metric in metrics:
            diff = full[metric] - off[metric]
            paired.append({"ablation": name, "metric": metric, "full_minus_ablation": float(diff.mean()),
                           "training_seed_sd": float(diff.std()) if len(diff) > 1 else float("nan"),
                           "n_training_seeds": len(diff)})
    pd.DataFrame(paired).to_csv(args.output / "paired_differences.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
