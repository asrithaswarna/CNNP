"""Phase 4: Comprehensive Multi-Seed Evaluation, Sweeps, Generalization & Ablation Suite."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from uav_opt.agents import (
    train_attention_ppo,
    train_base_dqn,
    train_cqi_predictor,
    train_offpolicy_agent,
)
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.inner_c3 import inner_layer_dp_mckp, inner_layer_lagrangian_bound
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.tables import DISTANCES_M
from uav_opt.video import compute_video_quality


def _ci95(vals: List[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    return float(1.96 * np.std(vals, ddof=1) / math.sqrt(len(vals)))


def _episodes_to_95pct(series: pd.Series) -> int:
    if len(series) < 2:
        return len(series)
    tail = float(series.iloc[-max(1, len(series) // 10) :].mean())
    base = float(series.iloc[0])
    target = base + 0.95 * (tail - base)
    if tail <= base:
        return 1
    hits = np.where(series.to_numpy() >= target)[0]
    return int(hits[0] + 1) if len(hits) > 0 else len(series)


def _summarize_runs(rows: List[Dict[str, Any]], group_cols: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return (
        df.groupby(group_cols, sort=False)
        .agg(
            mean_quality=("mean_quality", "mean"),
            ci95_quality=("mean_quality", lambda x: _ci95(list(x))),
            jain_fi=("jain_fi", "mean"),
            p5_quality=("p5_quality", "mean"),
            outage_pct=("outage_pct", "mean"),
            sum_mcs_mbps=("sum_mcs_mbps", "mean"),
            sum_video_mbps=("sum_video_mbps", "mean"),
            spec_eff_pct=("spec_eff_pct", "mean"),
            waste_mbps=("waste_mbps", "mean"),
            q_std=("q_std", "mean"),
            bler_pct=("bler_pct", "mean"),
            p95_latency_ms=("p95_latency_ms", "mean"),
            switches_per_sec=("switches_per_sec", "mean"),
            ms_per_tti=("ms_per_tti", "mean"),
        )
        .reset_index()
    )


def _extract_row(res: Dict[str, Any], w: int, extra: Dict[str, Any]) -> Dict[str, Any]:
    r_mcs = float(np.mean(res["R_mcs_sum"][w:]))
    r_v = float(np.mean(res["R_v_sum"][w:]))
    row = dict(extra)
    row.update(
        {
            "mean_quality": float(np.mean(res["Q_t"][w:])),
            "q_std": float(np.std(res["Q_t"][w:])),
            "p5_quality": res["p5_quality"],
            "jain_fi": res["jains_fi"],
            "outage_pct": float(np.mean(res["outage_rate"]) * 100.0),
            "sum_mcs_mbps": r_mcs,
            "sum_video_mbps": r_v,
            "waste_mbps": float(np.mean(res["waste_mbps"][w:])),
            "spec_eff_pct": (r_v / r_mcs * 100.0) if r_mcs > 0 else 0.0,
            "bler_pct": float(np.mean(res["bler_hist"][w:]) * 100.0),
            "p95_latency_ms": res["p95_latency_ms"],
            "switches_per_sec": res.get("switches_per_sec", 0.0),
            "ms_per_tti": res["ms_per_tti"],
        }
    )
    return row


def run_phase4_evaluation(
    cfg: SimConfig,
    output_dir: Path,
    seed: int = 42,
    fast: bool = False,
) -> Dict[str, Any]:
    """Run complete Phase 4 multi-seed evaluation, sweeps, generalization & ablations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sim = LAWNChannelSimulator(cfg)
    T_eval = 100 if fast else cfg.eval_steps
    w = min(cfg.warmup_ttis, max(0, T_eval - 10))
    seeds = cfg.eval_seeds

    # 1. Train agents on training seeds (separate from validation & test seeds)
    predictor, pred_stats = train_cqi_predictor(cfg, seed=seed)
    dqn_agent, dqn_hist = train_base_dqn(cfg, seed=seed)
    ppo_agent, ppo_hist = train_attention_ppo(cfg, predictor=predictor, seed=seed)

    cfg_scalar = replace(cfg, ppo_scalar_alpha=True)
    ppo_scalar, _ = train_attention_ppo(cfg_scalar, predictor=predictor, seed=seed)

    cfg_mlp = replace(cfg, use_attention=False)
    ppo_mlp, _ = train_attention_ppo(cfg_mlp, predictor=predictor, seed=seed)

    sac_agent, sac_hist = train_offpolicy_agent(cfg, algo="sac", predictor=predictor, seed=seed)
    td3_agent, td3_hist = train_offpolicy_agent(cfg, algo="td3", predictor=predictor, seed=seed)

    # Validation-seed sweep for Best Fixed Alpha (separate from eval_seeds)
    val_seeds = (11, 22, 33)
    alpha_candidates = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
    best_alpha, best_val_q = 1.0, -1e9
    for a_cand in alpha_candidates:
        qs = []
        for vs in val_seeds:
            ep_v = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T_eval, seed=vs)
            res_v = evaluate_scheduler(ep_v, "Best Fixed Alpha", cfg, fixed_alpha=a_cand)
            qs.append(float(np.mean(res_v["Q_t"][w:])))
        if float(np.mean(qs)) > best_val_q:
            best_val_q = float(np.mean(qs))
            best_alpha = a_cand

    # 2. Main 10-seed benchmark across all baselines
    bench_rows: List[Dict[str, Any]] = []
    for s_eval in seeds:
        ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T_eval, seed=s_eval)
        for m, kwargs in (
            ("Base Paper (DQN)", {"dqn_agent": dqn_agent}),
            ("Proportional Fair (PF)", {}),
            ("Best-CQI", {}),
            ("Round Robin (RR)", {}),
            (f"Best Fixed Alpha ({best_alpha:.2f})", {"mode_override": "Best Fixed Alpha", "fixed_alpha": best_alpha}),
            ("Proposed (Attention-PPO)", {"mode_override": "Proposed (C1-C5)", "ppo_agent": ppo_agent, "predictor": predictor}),
            ("Scalar-Alpha PPO", {"mode_override": "Proposed (C1-C5)", "ppo_agent": ppo_scalar, "predictor": predictor}),
            ("SAC (Per-UAV)", {"mode_override": "Proposed (C1-C5)", "ppo_agent": sac_agent, "predictor": predictor}),
            ("TD3 (Per-UAV)", {"mode_override": "Proposed (C1-C5)", "ppo_agent": td3_agent, "predictor": predictor}),
        ):
            m_call = kwargs.pop("mode_override", m)
            res = evaluate_scheduler(ep, m_call, cfg, **kwargs)
            bench_rows.append(_extract_row(res, w, {"algorithm": m, "seed": s_eval}))

    main_df = _summarize_runs(bench_rows, ["algorithm"])
    main_df.to_csv(output_dir / "phase4_main_benchmark_10seeds.csv", index=False)

    # Convergence speed table
    conv_df = pd.DataFrame(
        [
            {"agent": "Base Paper (DQN)", "episodes_to_95pct": _episodes_to_95pct(dqn_hist["dqn_reward_ma"])},
            {"agent": "Proposed (Attention-PPO)", "episodes_to_95pct": _episodes_to_95pct(ppo_hist["ppo_reward_ma"])},
            {"agent": "SAC (Per-UAV)", "episodes_to_95pct": _episodes_to_95pct(sac_hist["sac_reward"])},
            {"agent": "TD3 (Per-UAV)", "episodes_to_95pct": _episodes_to_95pct(td3_hist["td3_reward"])},
        ]
    )
    conv_df.to_csv(output_dir / "phase4_convergence_speed.csv", index=False)

    # 3. Small-K DP & Lagrangian upper bound (K=6, N=18)
    dp_rows: List[Dict[str, Any]] = []
    bt_grid = cfg.discrete_bitrates()
    T_dp = min(T_eval, 40)
    for s_eval in seeds:
        ep_sm = sim.generate(K=6, N=18, T=T_dp, seed=s_eval + 900)
        res_c3 = evaluate_scheduler(ep_sm, "Proposed (C1-C5)", cfg, ppo_agent=ppo_agent, predictor=predictor)
        res_pf = evaluate_scheduler(ep_sm, "Proportional Fair (PF)", cfg)
        dp_qs, lag_qs = [], []
        rv_dp_hist = np.zeros((T_dp, 6), dtype=float)
        for t in range(T_dp):
            q_dp, _ = inner_layer_dp_mckp(ep_sm.cqi_obs[t], ep_sm.theta_k, ep_sm.beta_k, rv_dp_hist, t, bt_grid, cfg.rb_bandwidth_mhz, cfg.window_size_t0)
            q_lag = inner_layer_lagrangian_bound(ep_sm.cqi_obs[t], ep_sm.theta_k, ep_sm.beta_k, rv_dp_hist, t, cfg.rb_bandwidth_mhz, cfg.window_size_t0)
            dp_qs.append(q_dp)
            lag_qs.append(q_lag)
            rv_dp_hist[t] = res_c3["R_v_hist"][t]
        dp_rows.append(
            {
                "seed": s_eval,
                "proposed_q": float(np.mean(res_c3["Q_t"][5:])),
                "pf_q": float(np.mean(res_pf["Q_t"][5:])),
                "dp_mckp_q": float(np.mean(dp_qs[5:])),
                "lagrangian_bound_q": float(np.mean(lag_qs[5:])),
            }
        )
    dp_df = pd.DataFrame(dp_rows).mean(numeric_only=True).to_frame().T
    dp_df.to_csv(output_dir / "phase4_dp_lagrangian_smallK.csv", index=False)

    # 4. Sweeps across 10 seeds (Bandwidth, K=8..40, Altitude, Bitrate step, Delay, Noise, Speed)
    sweep_modes = [
        ("Proposed (Attention-PPO)", "Proposed (C1-C5)", {"ppo_agent": ppo_agent, "predictor": predictor}),
        ("Base Paper (DQN)", "Base Paper (DQN)", {"dqn_agent": dqn_agent}),
        ("Proportional Fair (PF)", "Proportional Fair (PF)", {}),
        ("Round Robin (RR)", "Round Robin (RR)", {}),
    ]

    def _run_sweep(param_name: str, values: List[Any], make_cfg_ep: Any) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for val in values:
            for s_eval in seeds:
                cfg_s, ep_s, bt_s = make_cfg_ep(val, s_eval)
                for label, m_call, kw in sweep_modes:
                    res = evaluate_scheduler(ep_s, m_call, cfg_s, bitrates=bt_s, **kw)
                    rows.append(_extract_row(res, w, {param_name: val, "algorithm": label, "seed": s_eval}))
        df_out = _summarize_runs(rows, [param_name, "algorithm"])
        df_out.to_csv(output_dir / f"phase4_sweep_{param_name}.csv", index=False)
        return df_out

    T_sw = 60 if fast else 150
    w_sw = min(cfg.warmup_ttis, T_sw - 10)
    w_orig = w
    w = w_sw

    bw_df = _run_sweep(
        "bandwidth_mhz", [5.0, 10.0, 15.0, 20.0],
        lambda bw, s: (cfg, sim.generate(K=20, N={5.0: 25, 10.0: 52, 15.0: 79, 20.0: 106}[bw], T=T_sw, seed=s + 10), None),
    )
    k_vals = [8, 12, 16, 20, 28, 36, 40] if not fast else [8, 16, 24, 32]
    k_df = _run_sweep(
        "num_uavs", k_vals,
        lambda k, s: (cfg, sim.generate(K=k, N=52, T=T_sw, seed=s + 20), None),
    )
    alt_df = _run_sweep(
        "altitude_m", [50.0, 100.0, 150.0],
        lambda alt, s: (replace(cfg, altitude_mean_m=alt), LAWNChannelSimulator(replace(cfg, altitude_mean_m=alt)).generate(K=20, N=52, T=T_sw, seed=s + 30), None),
    )
    step_df = _run_sweep(
        "bitrate_step_mbps", [0.33, 0.50, 1.00],
        lambda st, s: (cfg, sim.generate(K=20, N=52, T=T_sw, seed=s + 40), cfg.discrete_bitrates(st)),
    )
    delay_df = _run_sweep(
        "cqi_delay_ttis", [0, 1, 2, 3, 4],
        lambda d, s: (replace(cfg, cqi_delay_ttis=d), sim.generate(K=20, N=52, T=T_sw, seed=s + 50, cqi_delay_ttis=d), None),
    )
    noise_df = _run_sweep(
        "cqi_noise_std", [0.0, 0.25, 0.45, 0.75, 1.0],
        lambda nz, s: (replace(cfg, cqi_est_error_std=nz), sim.generate(K=20, N=52, T=T_sw, seed=s + 60, cqi_est_error_std=nz), None),
    )
    spd_df = _run_sweep(
        "uav_speed_mps", [0.0, 5.0, 12.0, 25.0, 40.0],
        lambda sp, s: (replace(cfg, uav_speed_mps=sp), LAWNChannelSimulator(replace(cfg, uav_speed_mps=sp)).generate(K=20, N=52, T=T_sw, seed=s + 70), None),
    )

    # 5. Zero-shot generalization: train PPO at K=12 only, test at K=8,16,24,32
    cfg_k12 = replace(cfg, num_uavs=12)
    ppo_k12, _ = train_attention_ppo(cfg_k12, predictor=predictor, seed=seed + 1)
    gen_rows: List[Dict[str, Any]] = []
    for k_test in (8, 16, 24, 32):
        for s_eval in seeds:
            ep_g = sim.generate(K=k_test, N=52, T=T_sw, seed=s_eval + 80)
            res_g = evaluate_scheduler(ep_g, "Proposed (C1-C5)", cfg, ppo_agent=ppo_k12, predictor=predictor)
            gen_rows.append(_extract_row(res_g, w, {"test_K": k_test, "algorithm": "Zero-Shot PPO (trained K=12)", "seed": s_eval}))
    gen_df = _summarize_runs(gen_rows, ["test_K", "algorithm"])
    gen_df.to_csv(output_dir / "phase4_zeroshot_generalization.csv", index=False)

    # 6. Full Ablation Table (under identical channel & link adaptation)
    w = w_orig
    ab_rows: List[Dict[str, Any]] = []
    ab_variants = [
        ("Base Paper (DQN)", "Base Paper (DQN)", cfg, {"dqn_agent": dqn_agent}),
        ("DQN + C3 Repair", "Ablation: DQN + C3 Repair", cfg, {"dqn_agent": dqn_agent}),
        ("Full Proposed (Attention-PPO, C1-C5)", "Proposed (C1-C5)", cfg, {"ppo_agent": ppo_agent, "predictor": predictor}),
        ("Scalar-Alpha PPO", "Proposed (C1-C5)", cfg_scalar, {"ppo_agent": ppo_scalar, "predictor": predictor}),
        ("Plain MLP PPO (No Attention)", "Proposed (C1-C5)", cfg_mlp, {"ppo_agent": ppo_mlp, "predictor": predictor}),
        ("No Predictor (C2 Off)", "Proposed (C1-C5)", replace(cfg, use_predictor=False), {"ppo_agent": ppo_agent, "predictor": None}),
        ("No Repair (C3 Off)", "Proposed (C1-C5)", replace(cfg, enable_repair=False), {"ppo_agent": ppo_agent, "predictor": predictor}),
        ("No Content-Aware (C4 Off)", "Proposed (C1-C5)", replace(cfg, content_aware=False), {"ppo_agent": ppo_agent, "predictor": predictor}),
        ("SAC (Per-UAV)", "Proposed (C1-C5)", cfg, {"ppo_agent": sac_agent, "predictor": predictor}),
        ("TD3 (Per-UAV)", "Proposed (C1-C5)", cfg, {"ppo_agent": td3_agent, "predictor": predictor}),
        ("No OLLA (C5 Off)", "Proposed (C1-C5)", replace(cfg, olla_enabled=False), {"ppo_agent": ppo_agent, "predictor": predictor}),
    ]
    for label, m_call, cfg_v, kw in ab_variants:
        for s_eval in seeds:
            ep_a = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T_eval, seed=s_eval, content_aware=cfg_v.content_aware)
            res_a = evaluate_scheduler(ep_a, m_call, cfg_v, **kw)
            ab_rows.append(_extract_row(res_a, w, {"variant": label, "seed": s_eval}))

    ab_df = _summarize_runs(ab_rows, ["variant"])
    q_dqn_base = float(ab_df.loc[ab_df["variant"] == "Base Paper (DQN)", "mean_quality"].values[0])
    ab_df["gain_vs_dqn_pct"] = ((ab_df["mean_quality"] / max(q_dqn_base, 1e-9)) - 1.0) * 100.0
    ab_df.to_csv(output_dir / "phase4_ablation_table.csv", index=False)

    return {
        "main_df": main_df,
        "conv_df": conv_df,
        "dp_df": dp_df,
        "ablation_df": ab_df,
        "gen_df": gen_df,
        "sweeps": {
            "bandwidth": bw_df,
            "num_uavs": k_df,
            "altitude": alt_df,
            "bitrate_step": step_df,
            "cqi_delay": delay_df,
            "cqi_noise": noise_df,
            "uav_speed": spd_df,
        },
        "pred_stats": pred_stats,
        "best_fixed_alpha": best_alpha,
    }
