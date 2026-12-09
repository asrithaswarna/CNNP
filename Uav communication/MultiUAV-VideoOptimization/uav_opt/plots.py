"""CSV Export and Matplotlib Publication Figure Suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uav_opt.channel_a2g import ChannelEpisode
from uav_opt.config import SimConfig
from uav_opt.tables import CQI_SE_TABLE, DISTANCES_M, MCS_SE_TABLE, VIDEO_COMPLEXITY_PROFILES

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["grid.alpha"] = 0.30
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#fcfcfd"

def export_results_csvs(
    output_dir: Path,
    summary_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    dqn_hist: pd.DataFrame,
    ppo_hist: pd.DataFrame,
    rep_results: Dict[str, Dict[str, Any]],
    rep_ep: ChannelEpisode,
) -> Dict[str, Path]:
    """Export all structured experimental CSV tables into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    p_sum = output_dir / "benchmark_summary.csv"
    summary_df.to_csv(p_sum, index=False)
    paths["benchmark_summary"] = p_sum

    p_dist = output_dir / "distance_ring_performance.csv"
    dist_df.to_csv(p_dist, index=False)
    paths["distance_rings"] = p_dist

    p_ab = output_dir / "ablation_study.csv"
    ablation_df.to_csv(p_ab, index=False)
    paths["ablation_study"] = p_ab

    p_hist = output_dir / "training_history.csv"
    pd.merge(dqn_hist, ppo_hist, on="episode", how="outer").to_csv(p_hist, index=False)
    paths["training_history"] = p_hist

    # Per-UAV detailed breakdown for Proposed (C1-C5)
    res_our = rep_results["Proposed (C1-C5)"]
    K = rep_ep.cqi_obs.shape[1]
    uav_rows = []
    for k in range(K):
        uav_rows.append(
            {
                "uav_id": f"UAV-{k+1:02d}",
                "distance_m": round(float(np.mean(rep_ep.distances_2d[:, k])), 1),
                "video_class": rep_ep.video_classes[k],
                "theta_k": round(float(rep_ep.theta_k[k]), 3),
                "mean_video_quality": round(float(np.mean(res_our["Q_tk"][20:, k])), 3),
                "mean_bw_mhz": round(float(np.mean(res_our["bw_uav"][20:, k])), 4),
                "mean_video_bitrate_mbps": round(float(np.mean(res_our["R_v_hist"][20:, k])), 3),
                "outage_pct": round(float(res_our["outage_rate"][k] * 100.0), 2),
            }
        )
    p_uav = output_dir / "per_uav_final_metrics.csv"
    pd.DataFrame(uav_rows).to_csv(p_uav, index=False)
    paths["per_uav_metrics"] = p_uav
    return paths


def _draw_tti_rrm_architecture_diagram(ax: matplotlib.axes.Axes) -> None:
    """Render a clean architectural flowchart explaining TTI transmission & BS RRM."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("(b) TTI-Level Video Streaming & Two-Layer RRM Pipeline", fontweight="bold", pad=8)

    boxes = [
        (0.3, 4.3, 2.7, 1.3, "#e3f2fd", "#1565c0", "1. UAV Sensing & Uplink CQI\n• 3D Mobility + LoS/NLoS\n• Delayed Report q_{t-tau}"),
        (3.6, 4.3, 2.8, 1.3, "#ede7f6", "#4527a0", "2. C2 LSTM Predictor (BS)\n• Forecasts true CQI q_hat\n• Mitigates delay & BLER"),
        (6.9, 4.3, 2.8, 1.3, "#fce4ec", "#ad1457", "3. C1+C4 Attention PPO\n• Per-UAV alpha_{t,k}\n• Content weights omega_{t,k}"),
        (6.9, 2.1, 2.8, 1.4, "#fff3e0", "#e65100", "4. C3 Bitrate-Aware Inner\n• Slack Reclaim (Waste->0)\n• Knapsack Edge Bundling"),
        (3.6, 2.1, 2.8, 1.4, "#e8f5e9", "#2e7d32", "5. Downlink RRM Feedback\n• RB Matrix x_{t,k,n}\n• Uniform MCS m* per UAV"),
        (0.3, 2.1, 2.7, 1.4, "#f3e5f5", "#6a1b9a", "6. UAV Video Adaptation\n• Select R^V <= R^{MCS}\n• Transmit TTI Video Stream"),
    ]
    for x, y, w, h, fc, ec, text in boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18", facecolor=fc, edgecolor=ec, lw=1.5
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1a1a1a")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.6, color="#37474f")
    ax.annotate("", xy=(3.55, 4.95), xytext=(3.05, 4.95), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.85, 4.95), xytext=(6.45, 4.95), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.3, 3.55), xytext=(8.3, 4.25), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.45, 2.8), xytext=(6.85, 2.8), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.05, 2.8), xytext=(3.55, 2.8), arrowprops=arrow_kw)
    ax.annotate("", xy=(1.65, 4.25), xytext=(1.65, 3.55), arrowprops=arrow_kw)

    # Constraints footer inside the diagram
    ax.text(
        5.0,
        0.75,
        "Hard Constraints per 1 ms TTI:\n"
        "Sum_k x_{t,k,n} = 1 (OFDMA)  |  R^{MCS}_{t,k} <= R^{CQI}_{t,k}  |  R^V_{t,k} in {0.33..10} <= R^{MCS}_{t,k}",
        ha="center",
        va="center",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5", edgecolor="#757575"),
    )


def generate_all_figures(
    output_dir: Path,
    cfg: SimConfig,
    rep_ep: ChannelEpisode,
    rep_results: Dict[str, Dict[str, Any]],
    summary_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    dqn_hist: pd.DataFrame,
    ppo_hist: pd.DataFrame,
    pred_stats: Dict[str, Any],
    exp_dfs: Dict[str, pd.DataFrame],
    show_plots: bool = True,
) -> List[Path]:
    """Generate and save 6 multi-panel Matplotlib figures covering all simulation aspects."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    our_k = "Proposed (C1-C5)"
    dqn_k = "Base Paper (DQN)"
    pf_k = "Proportional Fair (PF)"
    rr_k = "Round Robin (RR)"
    cqi_k = "Best-CQI"
    sched_order = [our_k, dqn_k, pf_k, rr_k, cqi_k]
    colors = ["#d62728", "#1f77b4", "#ffaa00", "#9467bd", "#2ca02c"]
    short_names = ["Proposed\n(C1-C5)", "Base Paper\n(DQN)", "PF", "RR", "Best-CQI"]

    # ==========================================================================
    # FIGURE 1: SYSTEM ARCHITECTURE, TTI WORKFLOW & ENVIRONMENT CONSTRAINTS
    # ==========================================================================
    fig1, ax1 = plt.subplots(2, 2, figsize=(15, 9.5), constrained_layout=True)
    fig1.suptitle(
        "Figure 1: LAWN Multi-UAV Deployment, TTI RRM Architecture & Physical Constraints",
        fontsize=13,
        fontweight="bold",
    )

    # (a) 2D/3D LAWN Ring Deployment & UAV Mobility Snapshot
    ax = ax1[0, 0]
    ring_colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]
    K = rep_ep.cqi_obs.shape[1]
    grp = max(1, K // 4)
    for g, d_m in enumerate(DISTANCES_M):
        s_i = slice(g * grp, (g + 1) * grp if g < 3 else K)
        ax.scatter(
            rep_ep.positions[0, s_i, 0],
            rep_ep.positions[0, s_i, 1],
            color=ring_colors[g],
            s=65,
            edgecolors="black",
            label=f"{int(d_m)}m Ring (h=80-120m)",
            zorder=4,
        )
        circle = plt.Circle((0, 0), d_m, color=ring_colors[g], fill=False, linestyle=":", alpha=0.45)
        ax.add_patch(circle)
    ax.scatter([0], [0], color="black", marker="^", s=160, label="Base Station (0,0,0)", zorder=5)
    ax.set_title("(a) Multi-UAV LAWN Deployment Rings (3D Mobility)", fontweight="bold")
    ax.set_xlabel("X Coordinate (m)")
    ax.set_ylabel("Y Coordinate (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True)

    # (b) TTI Video Streaming & RRM Pipeline Flowchart
    _draw_tti_rrm_architecture_diagram(ax1[0, 1])

    # (c) Content-Aware Video Quality Curves (C4)
    ax = ax1[1, 0]
    r_grid = np.linspace(0.15, 10.0, 200)
    for cls_name, (th, bt), col in zip(
        VIDEO_COMPLEXITY_PROFILES.keys(),
        VIDEO_COMPLEXITY_PROFILES.values(),
        ["#2ca02c", "#1f77b4", "#d62728"],
    ):
        q_curve = np.maximum(th * np.log10(bt * r_grid), 0.0)
        ax.plot(r_grid, q_curve, lw=2.2, color=col, label=f"{cls_name}: theta={th}, beta={bt}")
    ax.axvspan(0.15, 1.8, color="#ffebee", alpha=0.55, label="Steep Marginal Utility Zone")
    ax.set_title("(c) Content-Aware Video Quality Curves Q_{t,k} (C4)", fontweight="bold")
    ax.set_xlabel("Moving-Average Video Bitrate R_bar^V (Mbps)")
    ax.set_ylabel("Video Quality Q_{t,k}")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(True)

    # (d) 3GPP TS 38.214 Spectral Efficiency + Elevation LoS Probability
    ax = ax1[1, 1]
    ax.plot(np.arange(1, 16), CQI_SE_TABLE[1:], "o-", color="#1f77b4", lw=2, label="CQI SE (TS 38.214 Table 5.2.2.1-3)")
    ax.plot(np.arange(0, 28) * (15.0 / 27.0), MCS_SE_TABLE, "s--", color="#d62728", lw=1.5, ms=3.5, label="MCS SE (scaled x-axis 0-27)")
    ax.set_title("(d) 3GPP TS 38.214 CQI/MCS Efficiency & LoS Model", fontweight="bold")
    ax.set_xlabel("CQI Index (1-15) [MCS 0-27 scaled]")
    ax.set_ylabel("Spectral Efficiency (bps/Hz)")
    ax2 = ax.twinx()
    dists_sw = np.linspace(200, 1800, 100)
    elev_sw = np.degrees(np.arctan2(cfg.altitude_mean_m, dists_sw))
    p_los_sw = 1.0 / (1.0 + 9.61 * np.exp(-0.16 * (elev_sw - 9.61)))
    ax2.plot(np.linspace(1, 15, 100), p_los_sw * 100.0, ":", color="#2ca02c", lw=2.2, label="LoS Prob (200->1800m)")
    ax2.set_ylabel("LoS Probability (%)", color="#2ca02c")
    ax2.set_ylim(0, 105)
    ax.legend(fontsize=7.5, loc="upper left")
    ax2.legend(fontsize=7.5, loc="center right")
    ax.grid(True)

    p1 = output_dir / "1_system_architecture_and_tti_workflow.png"
    fig1.savefig(p1, dpi=200)
    saved.append(p1)

    # ==========================================================================
    # FIGURE 2: TRAINING CONVERGENCE & LSTM CHANNEL PREDICTION (C1 & C2)
    # ==========================================================================
    fig2, ax2_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig2.suptitle(
        "Figure 2: DRL Training Convergence (DQN vs. Attention-PPO) & LSTM Channel Prediction",
        fontsize=13,
        fontweight="bold",
    )

    # (a) Episode Reward Convergence
    ax = ax2_grid[0, 0]
    ax.plot(ppo_hist["episode"], ppo_hist["ppo_reward"], alpha=0.22, color="#d62728", label="Proposed PPO (Raw)")
    ax.plot(ppo_hist["episode"], ppo_hist["ppo_reward_ma"], lw=2.3, color="#d62728", label="Proposed PPO (8-Ep MA)")
    ax_r = ax.twinx()
    ax_r.plot(dqn_hist["episode"], dqn_hist["dqn_reward"], alpha=0.30, color="#1f77b4", label="Base DQN Gain (Raw)")
    ax_r.plot(dqn_hist["episode"], dqn_hist["dqn_reward_ma"], lw=2.0, linestyle="--", color="#1f77b4", label="Base DQN Gain (8-Ep MA)")
    ax.set_title("(a) DRL Training Reward Convergence", fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("PPO Shaped Episode Reward", color="#d62728")
    ax_r.set_ylabel("DQN Relative Gain (Q - Q_PF)", color="#1f77b4")
    ax.legend(fontsize=7.5, loc="upper left")
    ax_r.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    # (b) Training Losses
    ax = ax2_grid[0, 1]
    ax.plot(dqn_hist["episode"], dqn_hist["dqn_loss"], lw=1.8, color="#1f77b4", label="Base DQN Bellman MSE Loss")
    ax.plot(ppo_hist["episode"], ppo_hist["ppo_value_loss"], lw=1.8, color="#d62728", label="Proposed PPO Critic Value Loss")
    ax.plot(range(1, len(pred_stats["loss_curve"]) + 1), np.array(pred_stats["loss_curve"]) * 1000.0, lw=1.8, color="#2ca02c", linestyle="-.", label="LSTM Predictor MSE (x1000)")
    ax.set_title("(b) Neural Network Training Loss Curves", fontweight="bold")
    ax.set_xlabel("Episode / Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(True)

    # (c) LSTM CQI Prediction vs Delayed Observation
    ax = ax2_grid[1, 0]
    t_slice = np.arange(len(pred_stats["sample_true"]))
    ax.plot(t_slice, pred_stats["sample_true"], lw=2.0, color="black", label="True Instantaneous CQI")
    ax.plot(t_slice, pred_stats["sample_obs"], lw=1.4, linestyle=":", color="#ff7f0e", label=f"Delayed Report (tau={cfg.cqi_delay_ttis})")
    ax.plot(t_slice, pred_stats["sample_pred"], lw=1.8, linestyle="--", color="#d62728", label=f"LSTM Predicted (MAE={pred_stats['lstm_mae']:.2f})")
    ax.set_title(
        f"(c) C2 LSTM CQI Prediction (+/-1 CQI Acc: LSTM {pred_stats['lstm_acc_1cqi']:.1f}% vs Last {pred_stats['persistence_acc_1cqi']:.1f}%)",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Mean CQI Level (1-15)")
    ax.legend(fontsize=7.8)
    ax.grid(True)

    # (d) Learned Per-UAV Priority Exponents alpha_{t,k} across Distance Rings
    ax = ax2_grid[1, 1]
    alpha_our = rep_results[our_k]["alpha_hist"][20:]
    ring_alphas = [np.mean(alpha_our[:, g * grp : (g + 1) * grp if g < 3 else K]) for g in range(4)]
    ring_stds = [np.std(alpha_our[:, g * grp : (g + 1) * grp if g < 3 else K]) for g in range(4)]
    bars = ax.bar(["400m", "800m", "1200m", "1600m"], ring_alphas, yerr=ring_stds, capsize=4, color=ring_colors, edgecolor="black", width=0.55)
    dqn_mean_a = float(np.mean(rep_results[dqn_k]["alpha_hist"][20:]))
    ax.axhline(dqn_mean_a, color="#1f77b4", linestyle="--", lw=2.0, label=f"Base DQN Scalar alpha = {dqn_mean_a:.2f}")
    for b, v in zip(bars, ring_alphas):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_title("(d) Learned Per-UAV Priority Exponent alpha_{t,k} by Distance (C1)", fontweight="bold")
    ax.set_xlabel("UAV Distance Ring")
    ax.set_ylabel("Priority Exponent alpha")
    ax.set_ylim(0, cfg.ppo_alpha_max + 0.25)
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y")

    p2 = output_dir / "2_training_convergence_and_prediction.png"
    fig2.savefig(p2, dpi=200)
    saved.append(p2)

    # ==========================================================================
    # FIGURE 3: TIME-FREQUENCY CHANNEL & RESOURCE BLOCK ALLOCATION MAPS
    # ==========================================================================
    fig3, ax3_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig3.suptitle("Figure 3: Time-Frequency Channel Dynamics & Base Station RB Allocation Maps", fontsize=13, fontweight="bold")

    # (a) Time-Frequency CQI Heatmap
    ax = ax3_grid[0, 0]
    im_cqi = ax.imshow(rep_ep.cqi_true[:40, 0, :30].T, cmap="viridis", aspect="auto", origin="lower", extent=[1, 40, 1, 30])
    fig3.colorbar(im_cqi, ax=ax, label="CQI Level (1-15)")
    ax.set_title("(a) Frequency-Selective CQI Heatmap (UAV-01, 40 TTIs x 30 RBs)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Resource Block Index")

    # (b) Best-CQI RB Grid
    ax = ax3_grid[0, 1]
    grid_cqi = np.argmax(rep_results[cqi_k]["x_hist"][:20, :, :26], axis=1).T + 1
    im_b = ax.imshow(grid_cqi, cmap="tab20", aspect="auto", origin="upper", extent=[1, 20, 26, 1], vmin=1, vmax=K)
    fig3.colorbar(im_b, ax=ax, label="UAV Index (1-20)")
    ax.set_title("(b) Best-CQI RB Allocation (Edge UAVs Starved)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Resource Block Index")

    # (c) Proposed (C1-C5) RB Grid
    ax = ax3_grid[1, 0]
    grid_our = np.argmax(rep_results[our_k]["x_hist"][:20, :, :26], axis=1).T + 1
    im_o = ax.imshow(grid_our, cmap="tab20", aspect="auto", origin="upper", extent=[1, 20, 26, 1], vmin=1, vmax=K)
    fig3.colorbar(im_o, ax=ax, label="UAV Index (1-20)")
    ax.set_title("(c) Proposed (C1-C5) RB Allocation (Balanced Edge Bundling)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Resource Block Index")

    # (d) Mean Bandwidth Allocated per UAV Index across Distance Zones
    ax = ax3_grid[1, 1]
    u_idx = np.arange(1, K + 1)
    for m_k, col, mk in zip([our_k, dqn_k, pf_k, cqi_k], ["#d62728", "#1f77b4", "#ffaa00", "#2ca02c"], ["o-", "s--", "d-.", "^:"]):
        ax.plot(u_idx, np.mean(rep_results[m_k]["bw_uav"][20:], axis=0), mk, color=col, lw=1.8, label=m_k)
    for g, (col, lbl) in enumerate(zip(["green", "blue", "orange", "red"], ["400m", "800m", "1200m", "1600m"])):
        ax.axvspan(g * grp + 0.5, (g + 1) * grp + 0.5, alpha=0.08, color=col, label=f"{lbl} Zone")
    ax.set_title("(d) Per-UAV Mean Allocated Bandwidth Across Distance Zones", fontweight="bold")
    ax.set_xlabel("UAV Index (1 to 20)")
    ax.set_ylabel("Allocated Bandwidth (MHz)")
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")
    ax.grid(True)

    p3 = output_dir / "3_channel_and_rb_allocation_maps.png"
    fig3.savefig(p3, dpi=200)
    saved.append(p3)

    # ==========================================================================
    # FIGURE 4: REAL-TIME FLEET PERFORMANCE & INFERENCE LATENCY
    # ==========================================================================
    fig4, ax4_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig4.suptitle("Figure 4: Real-Time Fleet Video Quality, Throughput & TTI Inference Latency", fontsize=13, fontweight="bold")
    t_ax = np.arange(15, rep_ep.cqi_obs.shape[0])

    # (a) Real-time Video Quality Q_t
    ax = ax4_grid[0, 0]
    for m_k, col in zip(sched_order, colors):
        q_smooth = pd.Series(rep_results[m_k]["Q_t"]).rolling(8, min_periods=1).mean().values
        ax.plot(t_ax, q_smooth[15:], color=col, lw=1.7, label=f"{m_k} ({np.mean(rep_results[m_k]['Q_t'][20:]):.2f})")
    ax.set_title("(a) Real-Time Fleet Video Quality Sum Q_t (Base Paper Fig. 8a)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Fleet Video Quality Q_t")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    # (b) Physical MCS Sum-Rate
    ax = ax4_grid[0, 1]
    for m_k, col in zip(sched_order, colors):
        r_sm = pd.Series(rep_results[m_k]["R_mcs_sum"]).rolling(12, min_periods=1).mean().values
        ax.plot(t_ax, r_sm[15:], color=col, lw=1.6, label=f"{m_k} ({np.mean(rep_results[m_k]['R_mcs_sum'][20:]):.1f}M)")
    ax.set_title("(b) Physical MCS Sum-Rate R^{MCS}_t (Base Paper Fig. 8b)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Physical Sum-Rate (Mbps)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True)

    # (c) Useful Delivered Video Bitrate Sum
    ax = ax4_grid[1, 0]
    for m_k, col in zip(sched_order, colors):
        v_sm = pd.Series(rep_results[m_k]["R_v_sum"]).rolling(12, min_periods=1).mean().values
        ax.plot(t_ax, v_sm[15:], color=col, lw=1.7, label=f"{m_k} ({np.mean(rep_results[m_k]['R_v_sum'][20:]):.1f}M)")
    ax.set_title("(c) Delivered Useful Video Bitrate Sum R^V_t (Post-BLER)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Useful Video Bitrate (Mbps)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    # (d) Real-time Online Execution Time per TTI vs 1 ms Deadline
    ax = ax4_grid[1, 1]
    lat_vals = [float(summary_df.loc[summary_df["algorithm"] == m, "ms_per_tti"].values[0]) for m in sched_order]
    bars = ax.bar(short_names, lat_vals, color=colors, edgecolor="black", width=0.52)
    ax.axhline(1.0, color="red", linestyle="--", lw=1.8, label="1.0 ms 5G/6G TTI Reference", zorder=2)
    for b, v in zip(bars, lat_vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f} ms",
            ha="center", va="bottom", fontweight="bold", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=4,
        )
    ax.set_title("(d) Measured Online Scheduling Time per TTI", fontweight="bold")
    ax.set_ylabel("Computation Time (ms / TTI)")
    ax.set_ylim(0, max(1.35, max(lat_vals) * 1.25))
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y")

    p4 = output_dir / "4_realtime_performance_and_quality.png"
    fig4.savefig(p4, dpi=200)
    saved.append(p4)

    # ==========================================================================
    # FIGURE 5: DISTANCE RINGS, FAIRNESS & QUANTIZATION WASTE
    # ==========================================================================
    fig5, ax5_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig5.suptitle("Figure 5: Distance-Ring Fairness, Edge Outage & Quantization Waste Elimination", fontsize=13, fontweight="bold")

    x_d = np.arange(4)
    w_b = 0.16
    dist_labels = ["400m\n(Close)", "800m\n(Mid)", "1200m\n(Far)", "1600m\n(Edge)"]

    # (a) Per-UAV Quality by Distance Ring
    ax = ax5_grid[0, 0]
    for i, (m_k, col) in enumerate(zip(sched_order, colors)):
        sub = dist_df[dist_df["algorithm"] == m_k]
        means = [float(sub[sub["distance_m"] == d]["mean_quality"].values[0]) for d in DISTANCES_M]
        stds = [float(sub[sub["distance_m"] == d]["std_quality"].values[0]) for d in DISTANCES_M]
        ax.bar(x_d + (i - 2) * w_b, means, yerr=stds, capsize=2.5, width=w_b, color=col, edgecolor="black", label=m_k)
    ax.set_xticks(x_d)
    ax.set_xticklabels(dist_labels, fontweight="bold")
    ax.set_ylabel("Per-UAV Video Quality")
    ax.set_ylim(bottom=0.0)
    ax.set_title("(a) Per-UAV Video Quality by Distance Ring (Fig. 11)", fontweight="bold")
    ax.legend(fontsize=7.2)
    ax.grid(True, axis="y")

    # (b) Zero-Bitrate Outage Rate by Distance Ring
    ax = ax5_grid[0, 1]
    for i, (m_k, col) in enumerate(zip(sched_order, colors)):
        sub = dist_df[dist_df["algorithm"] == m_k]
        outs = [float(sub[sub["distance_m"] == d]["outage_pct"].values[0]) for d in DISTANCES_M]
        ax.bar(x_d + (i - 2) * w_b, outs, width=w_b, color=col, edgecolor="black", label=m_k)
    ax.set_xticks(x_d)
    ax.set_xticklabels(dist_labels, fontweight="bold")
    ax.set_ylabel("Zero-Bitrate Outage (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(b) Zero-Bitrate Outage Rate by Distance Ring", fontweight="bold")
    ax.legend(fontsize=7.2)
    ax.grid(True, axis="y")

    # (c) Useful Video Bitrate vs Quantization Waste Stacked Bar
    ax = ax5_grid[1, 0]
    useful = [float(summary_df.loc[summary_df["algorithm"] == m, "mean_video_bitrate_mbps"].values[0]) for m in sched_order]
    waste = [float(summary_df.loc[summary_df["algorithm"] == m, "quantization_waste_mbps"].values[0]) for m in sched_order]
    effs = [float(summary_df.loc[summary_df["algorithm"] == m, "spectrum_efficiency_pct"].values[0]) for m in sched_order]
    ax.bar(short_names, useful, color="#2ca02c", edgecolor="black", width=0.52, label="Useful Video Bitrate (R^V)")
    ax.bar(short_names, waste, bottom=useful, color="#d62728", hatch="//", edgecolor="black", width=0.52, label="Quantization Waste (R^{MCS} - R^V)")
    for i in range(len(sched_order)):
        tot = useful[i] + waste[i]
        ax.text(i, tot + 0.6, f"Waste: {waste[i]:.2f}M\n({effs[i]:.1f}% Eff)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, max(u + w for u, w in zip(useful, waste)) + 8.0)
    ax.set_ylabel("Mean Fleet Rate (Mbps)")
    ax.set_title("(c) Spectrum Efficiency & Quantization Waste (C3)", fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, axis="y")

    # (d) Jain's Fairness & 5th-Percentile Worst-UAV Quality
    ax = ax5_grid[1, 1]
    jfis = [float(summary_df.loc[summary_df["algorithm"] == m, "jain_fairness_index"].values[0]) for m in sched_order]
    p5s = [float(summary_df.loc[summary_df["algorithm"] == m, "p5_uav_quality"].values[0]) for m in sched_order]
    x_f = np.arange(len(sched_order))
    b1 = ax.bar(x_f - 0.18, jfis, width=0.34, color="#1f77b4", edgecolor="black", label="Jain's Fairness Index (0-1)")
    ax_p5 = ax.twinx()
    b2 = ax_p5.bar(x_f + 0.18, p5s, width=0.34, color="#ff7f0e", edgecolor="black", label="5th-Percentile UAV Quality")
    for b, v in zip(b1, jfis):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1f77b4")
    for b, v in zip(b2, p5s):
        ax_p5.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#d35400")
    ax.set_xticks(x_f)
    ax.set_xticklabels(short_names, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax_p5.set_ylim(0, max(p5s) * 1.25 + 0.2)
    ax.set_ylabel("Jain's Fairness Index", color="#1f77b4")
    ax_p5.set_ylabel("5th-Percentile Quality", color="#d35400")
    ax.set_title("(d) Fairness Index & Worst-UAV (5th-Percentile) Quality", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")
    ax_p5.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, axis="y")

    p5 = output_dir / "5_distance_fairness_and_spectrum_efficiency.png"
    fig5.savefig(p5, dpi=200)
    saved.append(p5)

    # ==========================================================================
    # FIGURE 6: SCALABILITY, ROBUSTNESS & COMPONENT ABLATION STUDY
    # ==========================================================================
    fig6, ax6_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig6.suptitle("Figure 6: Scalability, Zero-Shot Generalization, CQI Delay Robustness & Ablation", fontsize=13, fontweight="bold")

    # (a) Bandwidth Scaling (5..20 MHz)
    ax = ax6_grid[0, 0]
    bw_df = exp_dfs["bandwidth"]
    x_bw = np.arange(4)
    for i, (m_k, col) in enumerate(zip(sched_order, colors)):
        sub = bw_df[bw_df["algorithm"] == m_k]
        vals = [float(sub[sub["bandwidth_mhz"] == b]["mean_quality"].values[0]) for b in (5.0, 10.0, 15.0, 20.0)]
        ax.bar(x_bw + (i - 2) * w_b, vals, width=w_b, color=col, edgecolor="black", label=m_k)
    ax.set_xticks(x_bw)
    ax.set_xticklabels(["5 MHz\n(25 RB)", "10 MHz\n(52 RB)", "15 MHz\n(79 RB)", "20 MHz\n(106 RB)"], fontweight="bold")
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(a) Bandwidth Scalability (Base Paper Fig. 9)", fontweight="bold")
    ax.legend(fontsize=7.2)
    ax.grid(True, axis="y")

    # (b) UAV Count Scaling & Zero-Shot Generalization
    ax = ax6_grid[0, 1]
    uav_df = exp_dfs["uav_count"]
    k_vals = [8, 12, 16, 20, 24]
    for m_k, col in zip(sched_order, colors):
        sub = uav_df[uav_df["algorithm"] == m_k]
        vals = [float(sub[sub["num_uavs"] == k]["mean_quality"].values[0]) for k in k_vals]
        ax.plot(k_vals, vals, "o-", color=col, lw=1.9, markersize=6, label=m_k)
    ax.set_xticks(k_vals)
    ax.set_xlabel("Number of UAVs K (Zero-Shot Attention Policy)")
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(b) Fleet Size Scaling & Zero-Shot Generalization (Fig. 10)", fontweight="bold")
    ax.legend(fontsize=7.5)
    ax.grid(True)

    # (c) CQI Reporting Delay Robustness & Bitrate Step Impact
    ax = ax6_grid[1, 0]
    dly_df = exp_dfs["cqi_delay"]
    taus = [0, 1, 2, 3, 4]
    for m_k, col in zip(["Proposed (C1-C5)", "Base Paper (DQN)", "Proportional Fair (PF)", "Best-CQI"], ["#d62728", "#1f77b4", "#ffaa00", "#2ca02c"]):
        sub = dly_df[dly_df["algorithm"] == m_k]
        vals = [float(sub[sub["cqi_delay_ttis"] == tau]["mean_quality"].values[0]) for tau in taus]
        ax.plot(taus, vals, "s-", color=col, lw=1.9, label=m_k)
    ax.set_xticks(taus)
    ax.set_xlabel("CQI Reporting Delay tau (TTIs)")
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(c) Robustness to CQI Reporting Delay (C2 + C5)", fontweight="bold")
    ax.legend(fontsize=7.8)
    ax.grid(True)

    # (d) Component Ablation Study (C1..C5)
    ax = ax6_grid[1, 1]
    ab_df = exp_dfs["ablation"]
    ab_labels = ["Base\nDQN", "+C3\nRepair", "+PPO/C4\n(No LSTM)", "Full\n(C1-C5)"]
    ab_q = ab_df["mean_quality"].tolist()
    ab_cols = ["#1f77b4", "#ff9800", "#9c27b0", "#d62728"]
    bars = ax.bar(ab_labels, ab_q, color=ab_cols, edgecolor="black", width=0.52)
    for b, v, eff in zip(bars, ab_q, ab_df["spectrum_eff_pct"].tolist()):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}\n({eff:.0f}% Eff)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(ab_q) * 1.18)
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(d) Component Ablation Study (imple.pdf Step 11)", fontweight="bold")
    ax.grid(True, axis="y")

    p6 = output_dir / "6_scalability_robustness_and_ablation.png"
    fig6.savefig(p6, dpi=200)
    saved.append(p6)

    if show_plots and matplotlib.get_backend().lower() != "agg":
        plt.show()
    else:
        plt.close("all")

    return saved


def generate_paper_figures(
    output_dir: Path,
    repro: Dict[str, Any],
    show_plots: bool = False,
) -> List[Path]:
    """Render Base Paper Figs. 7-12 with 95% CI error bars."""
    if not show_plots:
        matplotlib.use("Agg", force=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    colors = {
        "Base Paper (DQN)": "#d62728",
        "Proportional Fair (PF)": "#1f77b4",
        "Round Robin (RR)": "#2ca02c",
        "Best-CQI": "#ff7f0e",
    }

    # Fig. 7: Training Convergence
    fig7, ax7 = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    dqn_hist = repro["dqn_hist"]
    ax7.plot(dqn_hist["episode"], dqn_hist["dqn_reward"], alpha=0.25, color="#d62728", label="Episode Reward")
    ax7.plot(dqn_hist["episode"], dqn_hist["dqn_reward_ma"], lw=2.0, color="#d62728", label="10-Ep Moving Avg")
    ax7.axhline(0.0, color="#555555", ls="--", lw=1.0, label="PF Baseline (alpha0=1)")
    ax7.set_xlabel("Training Episode")
    ax7.set_ylabel("Episode Reward (Q_t - Q_PF)")
    ax7.set_title("Fig. 7: Base Paper DQN Training Convergence")
    ax7.legend()
    ax7.grid(True)
    p7 = output_dir / "paper_fig7_convergence.png"
    fig7.savefig(p7, dpi=200)
    saved.append(p7)

    # Fig. 8: Real-time Quality & Sum-Rate
    fig8, (ax8a, ax8b) = plt.subplots(2, 1, figsize=(9.0, 6.2), sharex=True, constrained_layout=True)
    rep = repro["rep_results"]
    for m, col in colors.items():
        ax8a.plot(rep[m]["Q_t"], label=m, color=col, lw=1.3)
        ax8b.plot(rep[m]["R_mcs_sum"], label=m, color=col, lw=1.3)
    ax8a.set_ylabel("System Video Quality Q_t")
    ax8a.set_title("Fig. 8: Real-Time Video Quality and MCS Sum-Rate")
    ax8a.legend(ncol=2, fontsize=8.5)
    ax8a.grid(True)
    ax8b.set_xlabel("TTI Index (1 ms)")
    ax8b.set_ylabel("Sum MCS Rate (Mbps)")
    ax8b.grid(True)
    p8 = output_dir / "paper_fig8_realtime.png"
    fig8.savefig(p8, dpi=200)
    saved.append(p8)

    # Fig. 9 & Fig. 10 & Fig. 12: Scalability & Bitrate Step (with 95% CI)
    fig9_12, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)
    for ax, df, xcol, xlabel, title in (
        (axes[0], repro["bw_df"], "bandwidth_mhz", "Bandwidth (MHz)", "Fig. 9: Bandwidth Scaling"),
        (axes[1], repro["uav_df"], "num_uavs", "Number of UAVs (K)", "Fig. 10: Fleet Size K"),
        (axes[2], repro["step_df"], "bitrate_step_mbps", "Bitrate Step (Mbps)", "Fig. 12: Bitrate Step"),
    ):
        for m, col in colors.items():
            sub = df[df["algorithm"] == m]
            ax.errorbar(sub[xcol], sub["mean_quality"], yerr=sub["ci95_quality"], marker="o", capsize=3, lw=1.6, color=col, label=m)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean System Video Quality")
        ax.set_title(title)
        ax.grid(True)
        ax.legend(fontsize=7.5)
    p9_12 = output_dir / "paper_figs_9_10_12_scaling.png"
    fig9_12.savefig(p9_12, dpi=200)
    saved.append(p9_12)

    # Fig. 11: Per-Distance Quality
    fig11, ax11 = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    t3 = repro["table3_df"]
    dists = sorted(t3["distance_m"].unique())
    x_pos = np.arange(len(dists))
    width = 0.19
    for idx, (m, col) in enumerate(colors.items()):
        sub = t3[t3["algorithm"] == m].set_index("distance_m").loc[dists]
        ax11.bar(x_pos + (idx - 1.5) * width, sub["mean_quality"], yerr=sub["ci95_quality"], width=width, capsize=2, color=col, edgecolor="black", label=m)
    ax11.set_xticks(x_pos)
    ax11.set_xticklabels([f"{d} m" for d in dists])
    ax11.set_ylabel("Per-UAV Mean Quality")
    ax11.set_title("Fig. 11: Per-UAV Video Quality by Distance Ring (10 seeds, 95% CI)")
    ax11.legend(fontsize=8.5)
    ax11.grid(True, axis="y")
    p11 = output_dir / "paper_fig11_per_distance.png"
    fig11.savefig(p11, dpi=200)
    saved.append(p11)

    if show_plots and matplotlib.get_backend().lower() != "agg":
        plt.show()
    else:
        plt.close("all")
    return saved
