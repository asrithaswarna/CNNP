"""Phase 4 figures, regenerated from the saved CSVs: `python -m uav_opt.experiments.phase4_figures <run_dir>`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_SWEEPS = (
    ("num_uavs", "Number of UAVs K"),
    ("bandwidth_mhz", "Bandwidth (MHz)"),
    ("bitrate_step_mbps", "Bitrate step (Mbps)"),
    ("cqi_delay_ttis", "CQI delay (TTIs)"),
    ("cqi_noise_std", "CQI estimation error std"),
    ("uav_speed_mps", "UAV speed (m/s)"),
    ("altitude_m", "UAV altitude (m)"),
)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _read(run_dir: Path, name: str) -> pd.DataFrame | None:
    p = run_dir / name
    return pd.read_csv(p) if p.exists() else None


def generate_phase4_figures(run_dir: Path | str) -> List[Path]:
    """Write benchmark, ablation, sweep, generalization and training-curve figures next to the CSVs."""
    run_dir = Path(run_dir)
    out: List[Path] = []

    main = _read(run_dir, "phase4_main_benchmark_10seeds.csv")
    if main is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        m = main.sort_values("mean_quality")
        err = m["ci95_quality"].fillna(0.0)
        ax.barh(m["algorithm"], m["mean_quality"], xerr=err, color="#3b82d4", capsize=3)
        ax.set_xlabel("Mean video quality")
        ax.set_title("Main benchmark (95% CI over training runs)")
        out.append(_save(fig, run_dir / "fig_phase4_benchmark.png"))

    ab = _read(run_dir, "phase4_ablation_table.csv")
    if ab is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        a = ab.sort_values("mean_quality")
        ax.barh(a["variant"], a["mean_quality"], xerr=a["ci95_quality"].fillna(0.0), color="#7c5cd8", capsize=3)
        ax.set_xlabel("Mean video quality")
        ax.set_title("Ablation (each variant retrained with the component off)")
        out.append(_save(fig, run_dir / "fig_phase4_ablation.png"))

    for key, xlabel in _SWEEPS:
        df = _read(run_dir, f"phase4_sweep_{key}.csv")
        if df is None:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for algo, g in df.groupby("algorithm", sort=False):
            g = g.sort_values(key)
            ax.errorbar(g[key], g["mean_quality"], yerr=g["ci95_quality"].fillna(0.0), marker="o", capsize=2, label=algo)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean video quality")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        out.append(_save(fig, run_dir / f"fig_phase4_sweep_{key}.png"))

    gen = _read(run_dir, "phase4_zeroshot_generalization.csv")
    if gen is not None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for algo, g in gen.groupby("algorithm", sort=False):
            g = g.sort_values("test_K")
            ax.errorbar(g["test_K"], g["mean_quality"], yerr=g["ci95_quality"].fillna(0.0), marker="o", capsize=2, label=algo)
        ax.set_xlabel("Test fleet size K (PPO trained on K in {8,12,16,20}, DQN on K=20)")
        ax.set_ylabel("Mean video quality")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        out.append(_save(fig, run_dir / "fig_phase4_generalization.png"))

    hist = _read(run_dir, "phase4_training_histories.csv")
    if hist is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for agent, col, ax in (("Base Paper (DQN)", "dqn_reward_ma", axes[0]), ("Proposed (Attention-PPO)", "ppo_reward_ma", axes[1])):
            h = hist[hist["agent"] == agent]
            if col not in h or h[col].isna().all():
                continue
            piv = h.pivot_table(index="episode", columns="training_seed", values=col)
            mu, sd = piv.mean(axis=1), piv.std(axis=1).fillna(0.0)
            ax.plot(mu.index, mu.values)
            ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, alpha=0.25)
            ax.set_title(agent)
            ax.set_xlabel("Training episode")
            ax.set_ylabel("Moving-average reward")
            ax.grid(alpha=0.3)
        out.append(_save(fig, run_dir / "fig_phase4_training_curves.png"))

        h = hist[hist["agent"] == "Proposed (Attention-PPO)"]
        if {"ppo_alpha_close", "ppo_alpha_edge", "lambda_outage"}.issubset(h.columns):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for col, lab in (("ppo_alpha_close", "close UAVs (400 m)"), ("ppo_alpha_edge", "edge UAVs (1600 m)")):
                s = h.groupby("episode")[col].mean().rolling(20, min_periods=1).mean()
                axes[0].plot(s.index, s.values, label=lab)
            axes[0].set_xlabel("Training episode")
            axes[0].set_ylabel("Mean priority exponent alpha")
            axes[0].legend()
            axes[0].grid(alpha=0.3)
            for col, lab in (("lambda_outage", "lambda_outage"), ("lambda_quality", "lambda_quality")):
                if col in h:
                    s = h.groupby("episode")[col].mean()
                    axes[1].plot(s.index, s.values, label=lab)
            axes[1].set_xlabel("Training episode")
            axes[1].set_ylabel("Dual variable")
            axes[1].legend()
            axes[1].grid(alpha=0.3)
            out.append(_save(fig, run_dir / "fig_phase4_alpha_and_duals.png"))

    cx = _read(run_dir, "phase4_complexity.csv")
    if cx is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(cx["scheduler"], cx["ms_per_tti"], color="#3b82d4")
        ax.set_xlabel(f"Decision time per TTI (ms), K={int(cx['K'].iloc[0])}, N={int(cx['N'].iloc[0])}")
        out.append(_save(fig, run_dir / "fig_phase4_complexity.png"))

    return out


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    for p in generate_phase4_figures(target):
        print(p)
