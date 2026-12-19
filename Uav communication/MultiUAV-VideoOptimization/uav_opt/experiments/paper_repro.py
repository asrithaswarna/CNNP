"""Phase 1: Faithful Base-Paper Reproduction Experiment Runner (Mao et al., IEEE JSTSP 2026)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from uav_opt.agents.dqn import BasePaperDQNAgent, train_base_dqn
from uav_opt.channel_paper import PaperChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.tables import DISTANCES_M


def _ci95(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(1.96 * np.std(values, ddof=1) / math.sqrt(len(values)))


def run_paper_reproduction(
    cfg: SimConfig,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Base Paper DQN and reproduce Figs. 7-12 & Table III over >= 10 seeds."""
    assert cfg.scenario == "paper", "run_paper_reproduction requires cfg.scenario == 'paper'"
    sim = PaperChannelSimulator(cfg)
    modes = ["Base Paper (DQN)", "Proportional Fair (PF)", "Round Robin (RR)", "Best-CQI"]
    # Extra rows (not part of the paper): the same C3 repair applied to each allocator
    modes += ["Ablation: DQN + C3 Repair", "PF + C3 Repair", "RR + C3 Repair"]
    modes += ["PF + Filter (No Repair)", "RR + Filter (No Repair)"]  # isolates the repair step from the filter/boost

    # 1. Train Base Paper DQN (Fig. 7)
    dqn_agent, dqn_hist = train_base_dqn(cfg, seed=seed)

    # 2. Main 10-seed benchmark (Fig. 8, Fig. 11, Table III)
    T_eval = cfg.eval_steps
    w = min(cfg.warmup_ttis, max(0, T_eval - 10))
    bench_rows: List[Dict[str, Any]] = []
    dist_rows: List[Dict[str, Any]] = []
    rep_results: Dict[str, Dict[str, Any]] = {}

    for s_idx, eval_seed in enumerate(cfg.eval_seeds):
        ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T_eval, seed=eval_seed)
        K = cfg.num_uavs
        grp_sz = max(1, K // 4)
        for m in modes:
            res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent)
            if s_idx == 0:
                rep_results[m] = res
            bench_rows.append(
                {
                    "algorithm": m,
                    "seed": eval_seed,
                    "mean_quality": float(np.mean(res["Q_t"][w:])),
                    "std_quality": float(np.std(res["Q_t"][w:])),
                    "mean_mcs_rate_mbps": float(np.mean(res["R_mcs_sum"][w:])),
                    "mean_video_bitrate_mbps": float(np.mean(res["R_v_sum"][w:])),
                    "jain_fairness": res["jains_fi"],
                    "ms_per_tti": res["ms_per_tti"],
                }
            )
            for g, dist in enumerate(DISTANCES_M):
                i0 = g * grp_sz
                i1 = (g + 1) * grp_sz if g < 3 else K
                dist_rows.append(
                    {
                        "algorithm": m,
                        "seed": eval_seed,
                        "distance_m": int(dist),
                        "mean_quality": float(np.mean(res["Q_tk"][w:, i0:i1])),
                        "mean_bw_mhz": float(np.mean(res["bw_uav"][w:, i0:i1])),
                        "var_bw_mhz": float(np.var(res["bw_uav"][w:, i0:i1])),
                    }
                )

    raw_bench = pd.DataFrame(bench_rows)
    summary_df = (
        raw_bench.groupby("algorithm", sort=False)
        .agg(
            mean_quality=("mean_quality", "mean"),
            ci95_quality=("mean_quality", lambda x: _ci95(list(x))),
            mean_mcs_rate_mbps=("mean_mcs_rate_mbps", "mean"),
            ci95_mcs_rate=("mean_mcs_rate_mbps", lambda x: _ci95(list(x))),
            mean_video_bitrate_mbps=("mean_video_bitrate_mbps", "mean"),
            jain_fairness=("jain_fairness", "mean"),
            ms_per_tti=("ms_per_tti", "mean"),
        )
        .reset_index()
    )

    table3_df = (
        pd.DataFrame(dist_rows)
        .groupby(["algorithm", "distance_m"], sort=False)
        .agg(
            mean_quality=("mean_quality", "mean"),
            ci95_quality=("mean_quality", lambda x: _ci95(list(x))),
            mean_bw_mhz=("mean_bw_mhz", "mean"),
            var_bw_mhz=("var_bw_mhz", "mean"),
        )
        .reset_index()
    )

    # 3. Fig. 9: Bandwidth scaling (5/10/15/20 MHz = 25/52/79/106 RBs) over all eval_seeds
    bw_rows: List[Dict[str, Any]] = []
    for bw_mhz, n_rbs in ((5.0, 25), (10.0, 52), (15.0, 79), (20.0, 106)):
        for eval_seed in cfg.eval_seeds:
            ep = sim.generate(K=20, N=n_rbs, T=T_eval, seed=eval_seed + 100)
            for m in modes:
                res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent)
                bw_rows.append(
                    {
                        "bandwidth_mhz": bw_mhz,
                        "total_rbs": n_rbs,
                        "algorithm": m,
                        "seed": eval_seed,
                        "mean_quality": float(np.mean(res["Q_t"][w:])),
                    }
                )
    bw_df = (
        pd.DataFrame(bw_rows)
        .groupby(["bandwidth_mhz", "total_rbs", "algorithm"], sort=False)
        .agg(mean_quality=("mean_quality", "mean"), ci95_quality=("mean_quality", lambda x: _ci95(list(x))))
        .reset_index()
    )

    # 4. Fig. 10: Fleet size K = 8, 12, 16, 20 over all eval_seeds
    uav_rows: List[Dict[str, Any]] = []
    for k_cnt in (8, 12, 16, 20):
        for eval_seed in cfg.eval_seeds:
            ep = sim.generate(K=k_cnt, N=52, T=T_eval, seed=eval_seed + 200)
            for m in modes:
                res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent)
                uav_rows.append(
                    {
                        "num_uavs": k_cnt,
                        "algorithm": m,
                        "seed": eval_seed,
                        "mean_quality": float(np.mean(res["Q_t"][w:])),
                    }
                )
    uav_df = (
        pd.DataFrame(uav_rows)
        .groupby(["num_uavs", "algorithm"], sort=False)
        .agg(mean_quality=("mean_quality", "mean"), ci95_quality=("mean_quality", lambda x: _ci95(list(x))))
        .reset_index()
    )

    # 5. Fig. 12: Bitrate step 0.33 / 0.50 / 1.00 Mbps over all eval_seeds
    step_rows: List[Dict[str, Any]] = []
    for b_step in (0.33, 0.50, 1.00):
        bt_grid = cfg.discrete_bitrates(b_step)
        for eval_seed in cfg.eval_seeds:
            ep = sim.generate(K=20, N=52, T=T_eval, seed=eval_seed + 300)
            for m in modes:
                res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent, bitrates=bt_grid)
                step_rows.append(
                    {
                        "bitrate_step_mbps": b_step,
                        "algorithm": m,
                        "seed": eval_seed,
                        "mean_quality": float(np.mean(res["Q_t"][w:])),
                    }
                )
    step_df = (
        pd.DataFrame(step_rows)
        .groupby(["bitrate_step_mbps", "algorithm"], sort=False)
        .agg(mean_quality=("mean_quality", "mean"), ci95_quality=("mean_quality", lambda x: _ci95(list(x))))
        .reset_index()
    )

    # Save CSVs
    output_dir.mkdir(parents=True, exist_ok=True)
    dqn_hist.to_csv(output_dir / "paper_fig7_dqn_training.csv", index=False)
    summary_df.to_csv(output_dir / "paper_summary_10seeds.csv", index=False)
    table3_df.to_csv(output_dir / "paper_table3_per_distance.csv", index=False)
    bw_df.to_csv(output_dir / "paper_fig9_bandwidth.csv", index=False)
    uav_df.to_csv(output_dir / "paper_fig10_num_uavs.csv", index=False)
    step_df.to_csv(output_dir / "paper_fig12_bitrate_step.csv", index=False)

    # Acceptance checks
    q_map = dict(zip(summary_df["algorithm"], summary_df["mean_quality"]))
    r_map = dict(zip(summary_df["algorithm"], summary_df["mean_mcs_rate_mbps"]))
    q_dqn = q_map["Base Paper (DQN)"]
    q_pf = q_map["Proportional Fair (PF)"]
    q_rr = q_map["Round Robin (RR)"]
    q_bc = q_map["Best-CQI"]
    gain_over_pf_pct = (q_dqn / q_pf - 1.0) * 100.0 if q_pf > 0 else 0.0

    # The base paper reports an average quality gain of up to 12.02% over the benchmarks.
    paper_gain_pct = 12.02
    acceptance = {
        "order_dqn_gt_pf_gt_rr_gt_bestcqi": bool(q_dqn > q_pf > q_rr > q_bc),
        "bestcqi_highest_sum_rate": bool(r_map["Best-CQI"] == max(r_map.values())),
        "bestcqi_lowest_quality": bool(q_bc == min(q_map.values())),
        "dqn_gain_over_pf_pct": float(gain_over_pf_pct),
        "paper_reported_gain_pct": paper_gain_pct,
        "dqn_gain_within_3pp_of_paper": bool(abs(gain_over_pf_pct - paper_gain_pct) <= 3.0),
    }
    with open(output_dir / "paper_acceptance.json", "w", encoding="utf-8") as fh:
        json.dump(acceptance, fh, indent=2)

    return {
        "dqn_agent": dqn_agent,
        "dqn_hist": dqn_hist,
        "rep_results": rep_results,
        "summary_df": summary_df,
        "table3_df": table3_df,
        "bw_df": bw_df,
        "uav_df": uav_df,
        "step_df": step_df,
        "acceptance": acceptance,
    }
