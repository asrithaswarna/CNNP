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
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.tables import DISTANCES_M
from uav_opt.video import compute_video_quality


def _ci95(vals: List[float]) -> float:
    if len(vals) <= 1:
        return float("nan")
    from scipy import stats

    critical = float(stats.t.ppf(0.975, len(vals) - 1))
    return float(critical * np.std(vals, ddof=1) / math.sqrt(len(vals)))


def _paired_training_tests(
    rows: List[Dict[str, Any]],
    label_field: str,
    pairs: List[Tuple[str, str]],
    metric: str = "mean_quality",
) -> pd.DataFrame:
    """Paired t-tests over independent training runs, pairing common channel seeds."""
    from scipy import stats

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(
        index=["training_seed", "seed"], columns=label_field, values=metric, aggfunc="mean"
    )
    out_rows = []
    for a, b in pairs:
        if a not in wide.columns or b not in wide.columns:
            continue
        diffs = (wide[a] - wide[b]).dropna().groupby(level="training_seed").mean().to_numpy()
        if not len(diffs):
            continue
        mean_diff = float(np.mean(diffs))
        if len(diffs) > 1:
            sd = float(np.std(diffs, ddof=1))
            se = sd / math.sqrt(len(diffs))
            critical = float(stats.t.ppf(0.975, len(diffs) - 1))
            p_value = float(stats.ttest_1samp(diffs, 0.0).pvalue) if sd > 0 else (0.0 if mean_diff else 1.0)
        else:
            se, critical, p_value = float("nan"), float("nan"), float("nan")
        out_rows.append({
            "A": a, "B": b, "metric": metric, "n_training_runs": len(diffs),
            "mean_diff_A_minus_B": mean_diff,
            "ci95_low": mean_diff - critical * se,
            "ci95_high": mean_diff + critical * se,
            "p_value": p_value, "significant_5pct_unadjusted": bool(p_value < 0.05) if np.isfinite(p_value) else False,
        })
    return pd.DataFrame(out_rows)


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


def _summarize_training_runs(rows: List[Dict[str, Any]], group_cols: List[str]) -> pd.DataFrame:
    """Average channel seeds within each independently trained policy first.

    Confidence intervals then use training runs as the independent units,
    avoiding treating repeated channel evaluations of one policy as independent.
    """
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    metric_cols = [
        "mean_quality", "jain_fi", "p5_quality", "outage_pct", "sum_mcs_mbps",
        "sum_video_mbps", "spec_eff_pct", "waste_mbps", "q_std", "bler_pct",
        "p95_latency_ms", "switches_per_sec", "ms_per_tti",
    ]
    per_train = df.groupby(group_cols + ["training_seed"], sort=False)[metric_cols].mean().reset_index()
    out = (
        per_train.groupby(group_cols, sort=False)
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
            training_runs=("training_seed", "nunique"),
        )
        .reset_index()
    )
    return out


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
    training_runs: int = 3,
) -> Dict[str, Any]:
    """Run complete Phase 4 multi-seed evaluation, sweeps, generalization & ablations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if training_runs <= 0:
        raise ValueError("training_runs must be positive")
    sim = LAWNChannelSimulator(cfg)
    T_eval = 100 if fast else cfg.eval_steps
    w = min(cfg.warmup_ttis, max(0, T_eval - 10))
    seeds = cfg.eval_seeds

    # Each policy is independently trained. Component-off ablations are also
    # retrained with that component disabled to avoid train/evaluation mismatch.
    model_banks: List[Dict[str, Any]] = []
    for run_i in range(training_runs):
        train_seed = seed + run_i * 10007
        predictor, pred_stats = train_cqi_predictor(cfg, seed=train_seed)
        dqn_agent, dqn_hist = train_base_dqn(cfg, seed=train_seed)
        ppo_agent, ppo_hist = train_attention_ppo(cfg, predictor=predictor, seed=train_seed)

        cfg_scalar = replace(cfg, ppo_scalar_alpha=True)
        ppo_scalar, _ = train_attention_ppo(cfg_scalar, predictor=predictor, seed=train_seed)

        cfg_mlp = replace(cfg, use_attention=False)
        ppo_mlp, _ = train_attention_ppo(cfg_mlp, predictor=predictor, seed=train_seed)

        cfg_no_predictor = replace(cfg, use_predictor=False)
        ppo_no_predictor, _ = train_attention_ppo(cfg_no_predictor, predictor=None, seed=train_seed)
        cfg_no_repair = replace(cfg, enable_repair=False)
        ppo_no_repair, _ = train_attention_ppo(cfg_no_repair, predictor=predictor, seed=train_seed)
        cfg_no_content = replace(cfg, content_aware=False)
        ppo_no_content, _ = train_attention_ppo(cfg_no_content, predictor=predictor, seed=train_seed)
        cfg_no_olla = replace(cfg, olla_enabled=False)
        ppo_no_olla, _ = train_attention_ppo(cfg_no_olla, predictor=predictor, seed=train_seed)
        cfg_no_eesm = replace(cfg, eesm_mcs=False)
        ppo_no_eesm, _ = train_attention_ppo(cfg_no_eesm, predictor=predictor, seed=train_seed)

        sac_agent, sac_hist = train_offpolicy_agent(cfg, algo="sac", predictor=predictor, seed=train_seed)
        td3_agent, td3_hist = train_offpolicy_agent(cfg, algo="td3", predictor=predictor, seed=train_seed)
        model_banks.append({
            "training_seed": train_seed, "predictor": predictor, "pred_stats": pred_stats,
            "dqn": dqn_agent, "dqn_hist": dqn_hist, "ppo": ppo_agent, "ppo_hist": ppo_hist,
            "scalar": ppo_scalar, "mlp": ppo_mlp, "no_predictor": ppo_no_predictor,
            "no_repair": ppo_no_repair, "no_content": ppo_no_content,
            "no_olla": ppo_no_olla, "no_eesm": ppo_no_eesm,
            "sac": sac_agent, "sac_hist": sac_hist, "td3": td3_agent, "td3_hist": td3_hist,
        })

    # Keep the first trained bank for single-policy sweeps and legacy artifacts.
    first_bank = model_banks[0]
    predictor, pred_stats = first_bank["predictor"], first_bank["pred_stats"]
    dqn_agent, dqn_hist = first_bank["dqn"], first_bank["dqn_hist"]
    ppo_agent, ppo_hist = first_bank["ppo"], first_bank["ppo_hist"]
    ppo_scalar, ppo_mlp = first_bank["scalar"], first_bank["mlp"]
    sac_agent, sac_hist = first_bank["sac"], first_bank["sac_hist"]
    td3_agent, td3_hist = first_bank["td3"], first_bank["td3_hist"]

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

    # 2. Crossed training/evaluation seed benchmark. Average evaluation channel
    # seeds within each trained policy before computing training-seed CIs.
    bench_rows: List[Dict[str, Any]] = []
    for bank in model_banks:
        for s_eval in seeds:
            ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T_eval, seed=s_eval)
            algorithm_specs = (
                ("Base Paper (DQN)", "Base Paper (DQN)", {"dqn_agent": bank["dqn"]}),
                ("Proportional Fair (PF)", "Proportional Fair (PF)", {}),
                ("Best-CQI", "Best-CQI", {}),
                ("Round Robin (RR)", "Round Robin (RR)", {}),
                (f"Best Fixed Alpha ({best_alpha:.2f})", "Best Fixed Alpha", {"fixed_alpha": best_alpha}),
                ("Proposed (Attention-PPO)", "Proposed (C1-C5)", {"ppo_agent": bank["ppo"], "predictor": bank["predictor"]}),
                ("Scalar-Alpha PPO", "Proposed (C1-C5)", {"ppo_agent": bank["scalar"], "predictor": bank["predictor"]}),
                ("SAC (Per-UAV)", "Proposed (C1-C5)", {"ppo_agent": bank["sac"], "predictor": bank["predictor"]}),
                ("TD3 (Per-UAV)", "Proposed (C1-C5)", {"ppo_agent": bank["td3"], "predictor": bank["predictor"]}),
            )
            for label, mode, kwargs in algorithm_specs:
                res = evaluate_scheduler(ep, mode, cfg, **kwargs)
                bench_rows.append(_extract_row(res, w, {
                    "algorithm": label, "seed": s_eval, "training_seed": bank["training_seed"]
                }))

    pd.DataFrame(bench_rows).to_csv(output_dir / "phase4_main_benchmark_raw.csv", index=False)
    training_means = (
        pd.DataFrame(bench_rows)
        .groupby(["algorithm", "training_seed"], sort=False)
        .mean(numeric_only=True)
        .reset_index()
        .drop(columns="seed")
    )
    training_means.to_csv(output_dir / "phase4_main_training_seed_means.csv", index=False)
    main_df = _summarize_training_runs(bench_rows, ["algorithm"])
    main_df.to_csv(output_dir / "phase4_main_benchmark_10seeds.csv", index=False)

    # Convergence speed table
    conv_rows = []
    for bank in model_banks:
        conv_rows.extend([
            {"agent": "Base Paper (DQN)", "training_seed": bank["training_seed"], "episodes_to_95pct": _episodes_to_95pct(bank["dqn_hist"]["dqn_reward_ma"])},
            {"agent": "Proposed (Attention-PPO)", "training_seed": bank["training_seed"], "episodes_to_95pct": _episodes_to_95pct(bank["ppo_hist"]["ppo_reward_ma"])},
            {"agent": "SAC (Per-UAV)", "training_seed": bank["training_seed"], "episodes_to_95pct": _episodes_to_95pct(bank["sac_hist"]["sac_reward"])},
            {"agent": "TD3 (Per-UAV)", "training_seed": bank["training_seed"], "episodes_to_95pct": _episodes_to_95pct(bank["td3_hist"]["td3_reward"])},
        ])
    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(output_dir / "phase4_convergence_speed.csv", index=False)

    # 3. (Removed) The DP / Lagrangian bound ignored link errors and was compared on the error-prone A2G channel.
    #    The valid one-step gap analysis on the error-free channel is `python -m uav_opt.experiments.sensitivity gap`.

    # 4. Sweeps across 10 seeds (Bandwidth, K=8..40, Altitude, Bitrate step, Delay, Noise, Speed)
    def _run_sweep(param_name: str, values: List[Any], make_cfg_ep: Any) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for bank in model_banks:
            sweep_modes = [
                ("Proposed (Attention-PPO)", "Proposed (C1-C5)", {"ppo_agent": bank["ppo"], "predictor": bank["predictor"]}),
                ("Base Paper (DQN)", "Base Paper (DQN)", {"dqn_agent": bank["dqn"]}),
                ("Proportional Fair (PF)", "Proportional Fair (PF)", {}),
                ("Round Robin (RR)", "Round Robin (RR)", {}),
            ]
            for val in values:
                for s_eval in seeds:
                    cfg_s, ep_s, bt_s = make_cfg_ep(val, s_eval)
                    for label, m_call, kw in sweep_modes:
                        res = evaluate_scheduler(ep_s, m_call, cfg_s, bitrates=bt_s, **kw)
                        rows.append(_extract_row(res, w, {
                            param_name: val, "algorithm": label, "seed": s_eval,
                            "training_seed": bank["training_seed"],
                        }))
        df_out = _summarize_training_runs(rows, [param_name, "algorithm"])
        pd.DataFrame(rows).to_csv(output_dir / f"phase4_sweep_{param_name}_raw.csv", index=False)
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
    gen_rows: List[Dict[str, Any]] = []
    for bank in model_banks:
        cfg_k12 = replace(cfg, num_uavs=12)
        ppo_k12, _ = train_attention_ppo(cfg_k12, predictor=bank["predictor"], seed=bank["training_seed"] + 1)
        for k_test in (8, 16, 24, 32):
            for s_eval in seeds:
                ep_g = sim.generate(K=k_test, N=52, T=T_sw, seed=s_eval + 80)
                res_g = evaluate_scheduler(ep_g, "Proposed (C1-C5)", cfg, ppo_agent=ppo_k12, predictor=bank["predictor"])
                gen_rows.append(_extract_row(res_g, w, {
                    "test_K": k_test, "algorithm": "Zero-Shot PPO (trained K=12)", "seed": s_eval,
                    "training_seed": bank["training_seed"],
                }))
    gen_df = _summarize_training_runs(gen_rows, ["test_K", "algorithm"])
    pd.DataFrame(gen_rows).to_csv(output_dir / "phase4_zeroshot_generalization_raw.csv", index=False)
    gen_df.to_csv(output_dir / "phase4_zeroshot_generalization.csv", index=False)

    # 6. Full Ablation Table (under identical channel & link adaptation)
    w = w_orig
    ab_rows: List[Dict[str, Any]] = []
    for bank in model_banks:
        ab_variants = [
            ("Base Paper (DQN)", "Base Paper (DQN)", cfg, {"dqn_agent": bank["dqn"]}),
            ("DQN + C3 Repair", "Ablation: DQN + C3 Repair", cfg, {"dqn_agent": bank["dqn"]}),
            ("Full Proposed (Attention-PPO, C1-C5)", "Proposed (C1-C5)", cfg, {"ppo_agent": bank["ppo"], "predictor": bank["predictor"]}),
            ("Scalar-Alpha PPO", "Proposed (C1-C5)", replace(cfg, ppo_scalar_alpha=True), {"ppo_agent": bank["scalar"], "predictor": bank["predictor"]}),
            ("Plain MLP PPO (No Attention)", "Proposed (C1-C5)", replace(cfg, use_attention=False), {"ppo_agent": bank["mlp"], "predictor": bank["predictor"]}),
            ("No Predictor (C2 Off)", "Proposed (C1-C5)", replace(cfg, use_predictor=False), {"ppo_agent": bank["no_predictor"], "predictor": None}),
            ("No Repair (C3 Off)", "Proposed (C1-C5)", replace(cfg, enable_repair=False), {"ppo_agent": bank["no_repair"], "predictor": bank["predictor"]}),
            ("No Content-Aware (C4 Off)", "Proposed (C1-C5)", replace(cfg, content_aware=False), {"ppo_agent": bank["no_content"], "predictor": bank["predictor"]}),
            ("SAC (Per-UAV)", "Proposed (C1-C5)", cfg, {"ppo_agent": bank["sac"], "predictor": bank["predictor"]}),
            ("TD3 (Per-UAV)", "Proposed (C1-C5)", cfg, {"ppo_agent": bank["td3"], "predictor": bank["predictor"]}),
            ("No OLLA (C5 Off)", "Proposed (C1-C5)", replace(cfg, olla_enabled=False), {"ppo_agent": bank["no_olla"], "predictor": bank["predictor"]}),
            ("No EESM (C5 Off)", "Proposed (C1-C5)", replace(cfg, eesm_mcs=False), {"ppo_agent": bank["no_eesm"], "predictor": bank["predictor"]}),
        ]
        for label, m_call, cfg_v, kw in ab_variants:
            for s_eval in seeds:
                ep_a = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T_eval, seed=s_eval, content_aware=cfg_v.content_aware)
                res_a = evaluate_scheduler(ep_a, m_call, cfg_v, **kw)
                ab_rows.append(_extract_row(res_a, w, {
                    "variant": label, "seed": s_eval, "training_seed": bank["training_seed"]
                }))

    pd.DataFrame(ab_rows).to_csv(output_dir / "phase4_ablation_table_raw.csv", index=False)
    ab_df = _summarize_training_runs(ab_rows, ["variant"])
    q_dqn_base = float(ab_df.loc[ab_df["variant"] == "Base Paper (DQN)", "mean_quality"].values[0])
    ab_df["gain_vs_dqn_pct"] = ((ab_df["mean_quality"] / max(q_dqn_base, 1e-9)) - 1.0) * 100.0
    ab_df.to_csv(output_dir / "phase4_ablation_table.csv", index=False)

    significance_rows = [
        {**row, "method": row["algorithm"]} for row in bench_rows
    ] + [
        {**row, "method": row["variant"]} for row in ab_rows
    ]
    paired_df = _paired_training_tests(
        significance_rows,
        "method",
        [
            ("Proposed (Attention-PPO)", "Base Paper (DQN)"),
            ("Proposed (Attention-PPO)", "Proportional Fair (PF)"),
            ("DQN + C3 Repair", "Base Paper (DQN)"),
            ("DQN + C3 Repair", "Full Proposed (Attention-PPO, C1-C5)"),
            ("Full Proposed (Attention-PPO, C1-C5)", "No Predictor (C2 Off)"),
            ("Full Proposed (Attention-PPO, C1-C5)", "No Repair (C3 Off)"),
            ("Full Proposed (Attention-PPO, C1-C5)", "No Content-Aware (C4 Off)"),
            ("Full Proposed (Attention-PPO, C1-C5)", "No OLLA (C5 Off)"),
            ("Full Proposed (Attention-PPO, C1-C5)", "No EESM (C5 Off)"),
        ],
    )
    paired_df.to_csv(output_dir / "phase4_paired_training_significance.csv", index=False)

    return {
        "main_df": main_df,
        "conv_df": conv_df,
        "ablation_df": ab_df,
        "paired_df": paired_df,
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
