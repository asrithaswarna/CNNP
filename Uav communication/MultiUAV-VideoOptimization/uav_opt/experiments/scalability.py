"""Scalability, Delay Robustness & Ablation Experiment Runner."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from uav_opt.agents.dqn import BasePaperDQNAgent
from uav_opt.agents.ppo import AttentionPPOAgent
from uav_opt.agents.predictor import ChannelPredictorLSTM
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.channel_paper import PaperChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.schedulers import evaluate_scheduler


def run_scalability_and_ablation(
    cfg: SimConfig,
    dqn_agent: BasePaperDQNAgent,
    ppo_agent: Optional[AttentionPPOAgent] = None,
    predictor: Optional[ChannelPredictorLSTM] = None,
) -> Dict[str, pd.DataFrame]:
    """Run Bandwidth, UAV Count (Zero-Shot), Bitrate Step, CQI Delay, and Ablation studies."""
    sim = PaperChannelSimulator(cfg) if cfg.scenario == "paper" else LAWNChannelSimulator(cfg)
    modes = ["Base Paper (DQN)", "Proportional Fair (PF)", "Best-CQI", "Round Robin (RR)"]
    # Same C3 repair on every allocator, so the sweeps show the repair gain separately from learning
    modes += ["Ablation: DQN + C3 Repair", "PF + C3 Repair", "RR + C3 Repair"]
    if ppo_agent is not None:
        modes.insert(0, "Proposed (C1-C5)")
    T_exp = 120
    w = 15

    # 1. Bandwidth Scaling: 5 MHz (25 RB) .. 20 MHz (106 RB) (Base Paper Fig. 9)
    bw_rows = []
    for bw_mhz, n_rbs in ((5.0, 25), (10.0, 52), (15.0, 79), (20.0, 106)):
        ep = sim.generate(K=20, N=n_rbs, T=T_exp, seed=77)
        for m in modes:
            res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
            bw_rows.append({"bandwidth_mhz": bw_mhz, "total_rbs": n_rbs, "algorithm": m, "mean_quality": float(np.mean(res["Q_t"][w:]))})

    # 2. Fleet Size Scaling & Zero-Shot Generalization: K in {8, 12, 16, 20, 24}
    uav_rows = []
    for k_cnt in (8, 12, 16, 20, 24):
        ep = sim.generate(K=k_cnt, N=52, T=T_exp, seed=88)
        for m in modes:
            res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
            uav_rows.append({"num_uavs": k_cnt, "algorithm": m, "mean_quality": float(np.mean(res["Q_t"][w:]))})

    # 3. Bitrate Step Size Impact: {0.33, 0.50, 1.00} Mbps (Base Paper Fig. 12)
    step_rows = []
    ep_step = sim.generate(K=20, N=52, T=T_exp, seed=99)
    for b_step in (0.33, 0.50, 1.00):
        bt_grid = cfg.discrete_bitrates(b_step)
        for m in modes:
            res = evaluate_scheduler(
                ep_step, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor, bitrates=bt_grid
            )
            step_rows.append(
                {
                    "bitrate_step_mbps": b_step,
                    "algorithm": m,
                    "mean_quality": float(np.mean(res["Q_t"][w:])),
                    "outage_pct": float(np.mean(res["outage_rate"]) * 100.0),
                }
            )

    # 4. Robustness to CQI Reporting Delay: tau in {0, 1, 2, 3, 4} TTIs (only meaningful for a2g)
    delay_rows = []
    if cfg.scenario == "a2g":
        delay_modes = [m for m in ("Proposed (C1-C5)", "Base Paper (DQN)", "Proportional Fair (PF)", "Best-CQI") if m in modes]
        for tau in (0, 1, 2, 3, 4):
            ep_d = sim.generate(K=20, N=52, T=T_exp, seed=55, cqi_delay_ttis=tau)
            for m in delay_modes:
                res = evaluate_scheduler(ep_d, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
                delay_rows.append(
                    {
                        "cqi_delay_ttis": tau,
                        "algorithm": m,
                        "mean_quality": float(np.mean(res["Q_t"][w:])),
                        "mean_bler_pct": float(np.mean(res["bler_hist"][w:]) * 100.0),
                    }
                )

    # 5. Component Ablation Study
    ab_rows = []
    if ppo_agent is not None:
        w_ab = min(cfg.warmup_ttis, max(0, cfg.eval_steps - 10))
        ep_ab_list = [sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.eval_steps, seed=s_ab) for s_ab in cfg.eval_seeds]
        ablation_variants = [
            ("1. Base Paper DQN (Scalar alpha, Greedy)", "Base Paper (DQN)"),
            ("2. + C3 Bitrate-Aware Repair (DQN+C3)", "Ablation: DQN + C3 Repair"),
            ("3. + Attention-PPO & Content (C1+C3+C4)", "Ablation: PPO + C3 (No LSTM)"),
            ("4. Full Proposed (C1-C5 w/ LSTM+BLER)", "Proposed (C1-C5)"),
        ]
        for label, mode_key in ablation_variants:
            qs, jfis, outs, effs, mss = [], [], [], [], []
            for ep_use in ep_ab_list:
                res = evaluate_scheduler(ep_use, mode_key, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
                r_mcs = float(np.mean(res["R_mcs_sum"][w_ab:]))
                r_v = float(np.mean(res["R_v_sum"][w_ab:]))
                qs.append(float(np.mean(res["Q_t"][w_ab:])))
                jfis.append(res["jains_fi"])
                outs.append(float(np.mean(res["outage_rate"]) * 100.0))
                effs.append((r_v / r_mcs * 100.0) if r_mcs > 0 else 0.0)
                mss.append(res["ms_per_tti"])
            ab_rows.append(
                {
                    "variant": label,
                    "mean_quality": round(float(np.mean(qs)), 2),
                    "jain_fairness": round(float(np.mean(jfis)), 4),
                    "outage_pct": round(float(np.mean(outs)), 2),
                    "spectrum_eff_pct": round(float(np.mean(effs)), 1),
                    "ms_per_tti": round(float(np.mean(mss)), 3),
                }
            )

    return {
        "bandwidth": pd.DataFrame(bw_rows),
        "uav_count": pd.DataFrame(uav_rows),
        "bitrate_step": pd.DataFrame(step_rows),
        "cqi_delay": pd.DataFrame(delay_rows),
        "ablation": pd.DataFrame(ab_rows),
    }
