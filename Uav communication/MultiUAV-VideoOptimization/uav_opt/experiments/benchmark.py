"""Multi-Seed Benchmark Evaluation Runner."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from uav_opt.agents.dqn import BasePaperDQNAgent
from uav_opt.agents.ppo import AttentionPPOAgent
from uav_opt.agents.predictor import ChannelPredictorLSTM
from uav_opt.channel_a2g import ChannelEpisode, LAWNChannelSimulator
from uav_opt.channel_paper import PaperChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.tables import DISTANCES_M


def run_multi_seed_benchmark(
    cfg: SimConfig,
    dqn_agent: BasePaperDQNAgent,
    ppo_agent: Optional[AttentionPPOAgent] = None,
    predictor: Optional[ChannelPredictorLSTM] = None,
) -> Tuple[Dict[str, Dict[str, Any]], ChannelEpisode, pd.DataFrame, pd.DataFrame]:
    """Evaluate all schedulers over multiple random seeds with confidence stats."""
    sim = PaperChannelSimulator(cfg) if cfg.scenario == "paper" else LAWNChannelSimulator(cfg)
    modes = [
        "Base Paper (DQN)",
        "Proportional Fair (PF)",
        "Round Robin (RR)",
        "Best-CQI",
    ]
    if ppo_agent is not None:
        modes.insert(0, "Proposed (C1-C5)")

    per_seed_rows: List[Dict[str, Any]] = []
    distance_rows: List[Dict[str, Any]] = []
    rep_results: Dict[str, Dict[str, Any]] = {}
    rep_episode: Optional[ChannelEpisode] = None

    for s_idx, seed in enumerate(cfg.eval_seeds):
        ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.eval_steps, seed=seed)
        if s_idx == 0:
            rep_episode = ep

        w = min(cfg.warmup_ttis, max(0, cfg.eval_steps - 10))
        for mode in modes:
            res = evaluate_scheduler(
                ep, mode, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor
            )
            if s_idx == 0:
                rep_results[mode] = res

            q_mean = float(np.mean(res["Q_t"][w:]))
            q_std = float(np.std(res["Q_t"][w:]))
            r_mcs = float(np.mean(res["R_mcs_sum"][w:]))
            r_v = float(np.mean(res["R_v_sum"][w:]))
            waste = float(np.mean(res["waste_mbps"][w:]))
            eff = (r_v / r_mcs * 100.0) if r_mcs > 0 else 0.0
            outage = float(np.mean(res["outage_rate"]) * 100.0)
            bler_pct = float(np.mean(res["bler_hist"][w:]) * 100.0)

            per_seed_rows.append(
                {
                    "algorithm": mode,
                    "seed": seed,
                    "mean_video_quality": q_mean,
                    "std_video_quality": q_std,
                    "p5_uav_quality": res["p5_quality"],
                    "mean_mcs_rate_mbps": r_mcs,
                    "mean_video_bitrate_mbps": r_v,
                    "quantization_waste_mbps": waste,
                    "spectrum_efficiency_pct": eff,
                    "jain_fairness_index": res["jains_fi"],
                    "mean_outage_pct": outage,
                    "mean_bler_pct": bler_pct,
                    "p95_latency_ms": res["p95_latency_ms"],
                    "mean_buffer_pkts": res["mean_buffer_pkts"],
                    "switches_per_sec": res.get("switches_per_sec", 0.0),
                    "ms_per_tti": res["ms_per_tti"],
                }
            )

            K = cfg.num_uavs
            grp_sz = max(1, K // 4)
            for g, dist in enumerate(DISTANCES_M):
                i0 = g * grp_sz
                i1 = (g + 1) * grp_sz if g < 3 else K
                distance_rows.append(
                    {
                        "algorithm": mode,
                        "seed": seed,
                        "distance_m": int(dist),
                        "mean_quality": float(np.mean(res["Q_tk"][w:, i0:i1])),
                        "std_quality": float(np.std(res["Q_tk"][w:, i0:i1])),
                        "mean_bw_mhz": float(np.mean(res["bw_uav"][w:, i0:i1])),
                        "outage_pct": float(np.mean(res["outage_rate"][i0:i1]) * 100.0),
                    }
                )

    raw_df = pd.DataFrame(per_seed_rows)
    summary_df = (
        raw_df.groupby("algorithm", sort=False)
        .agg(
            mean_video_quality=("mean_video_quality", "mean"),
            ci95_quality=("mean_video_quality", lambda x: 1.96 * np.std(x, ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0),
            std_video_quality=("std_video_quality", "mean"),
            p5_uav_quality=("p5_uav_quality", "mean"),
            mean_mcs_rate_mbps=("mean_mcs_rate_mbps", "mean"),
            mean_video_bitrate_mbps=("mean_video_bitrate_mbps", "mean"),
            quantization_waste_mbps=("quantization_waste_mbps", "mean"),
            spectrum_efficiency_pct=("spectrum_efficiency_pct", "mean"),
            jain_fairness_index=("jain_fairness_index", "mean"),
            mean_outage_pct=("mean_outage_pct", "mean"),
            mean_bler_pct=("mean_bler_pct", "mean"),
            p95_latency_ms=("p95_latency_ms", "mean"),
            mean_buffer_pkts=("mean_buffer_pkts", "mean"),
            switches_per_sec=("switches_per_sec", "mean"),
            ms_per_tti=("ms_per_tti", "mean"),
        )
        .reset_index()
    )
    dist_df = (
        pd.DataFrame(distance_rows)
        .groupby(["algorithm", "distance_m"], sort=False)
        .agg(
            mean_quality=("mean_quality", "mean"),
            std_quality=("std_quality", "mean"),
            mean_bw_mhz=("mean_bw_mhz", "mean"),
            outage_pct=("outage_pct", "mean"),
        )
        .reset_index()
    )
    assert rep_episode is not None
    return rep_results, rep_episode, summary_df, dist_df
