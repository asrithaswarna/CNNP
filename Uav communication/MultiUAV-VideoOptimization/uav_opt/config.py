"""Centralized Simulation Configuration, Seeding, and Run Logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


@dataclass
class SimConfig:
    """Centralized simulation, channel, video, and DRL hyperparameter registry."""

    # --- Scenario & Execution Control ---
    scenario: str = "a2g"                  # "paper" (error-free CQI random walk) or "a2g" (3GPP LAWN)
    run_id: str = ""                       # Optional run identifier; auto-generated if empty
    master_seed: int = 42                  # Master seed for training/predictor reproducibility

    # --- Physical Layer & LAWN Deployment (Base Paper Table II + C5) ---
    num_uavs: int = 20                     # K: Number of surveillance UAVs
    total_rbs: int = 52                    # N: Resource Blocks (52 -> 10 MHz)
    bandwidth_mhz: float = 10.0            # System channel bandwidth (MHz)
    rb_bandwidth_mhz: float = 0.180        # B_0: 180 kHz per RB (12 subcarriers x 15 kHz)
    tti_duration_ms: float = 1.0           # 1 TTI = 1 ms (15 kHz SCS)
    carrier_freq_ghz: float = 3.5          # f_c: Mid-band 5G/6G LAWN carrier
    tx_power_dbm: float = 30.0             # Uplink UAV transmit power (1.0 W)
    noise_figure_db: float = 7.0           # BS receiver noise figure (dB)
    altitude_mean_m: float = 100.0         # Mean UAV flight altitude (m)
    altitude_jitter_m: float = 20.0        # Altitude variation [80m, 120m] (C5)
    uav_speed_mps: float = 12.0            # 3D UAV orbital/waypoint speed (m/s)
    mobility_mode: str = "waypoint"        # "waypoint" or "circular"
    mobility_time_scale: float = 25.0      # Physical mobility step multiplier per TTI
    uplink_power_cap: bool = True          # Split total UAV Tx power across allocated RBs
    power_ref_rbs: float = 4.0             # Nominal RB count for full per-RB Tx power
    harq_enabled: bool = True              # Enable HARQ retransmissions & latency/buffer tracking
    harq_max_retx: int = 3                 # Max HARQ retransmissions
    harq_rtt_ttis: int = 4                 # HARQ round-trip time (TTIs)
    harq_chase_gain: float = 0.5           # Chase-combining BLER reduction per retx
    harq_uses_rbs: bool = True             # Retransmissions occupy RBs (False = free retransmissions, optimistic)
    rr_seed_frac: float = 0.0              # Share of RBs seeded to the rotating Round-Robin owner before repair (0 = off)
    rb_cap_factor: float = 1.5             # Per-UAV RB cap = ceil(factor * N / K) in the C3 inner layer (0 = off, >= 1 to enable)
    cqi_backoff: float = 0.0               # Conservative CQI back-off (CQI steps) in the C3 planning table, applied to every C3 policy alike

    cqi_delay_ttis: int = 2                # CQI feedback reporting delay tau (TTIs)
    cqi_est_error_std: float = 0.45        # CQI estimation noise std (CQI units)
    bler_steepness: float = 4.5            # Logistic BLER slope when R^{MCS} > R^{CQI,true}

    # --- Video Bitrate & Quality Utility Model (Eq. 14-18 + C4) ---
    window_size_t0: int = 10               # T_0: Moving average window (TTIs)
    bitrate_step_mbps: float = 0.33        # Discrete bitrate increment (Mbps)
    max_bitrate_mbps: float = 10.0         # Maximum discrete video bitrate c_S (Mbps)
    theta_base: float = 0.976              # Base Paper global theta
    beta_base: float = 143.2               # Base Paper global beta
    content_aware: bool = True             # C4: the SCHEDULER may use per-UAV (theta_k, beta_k); the true quality model is unchanged
    content_hetero: float = 1.0            # TRUE content heterogeneity: 0 = all Medium, 1 = shipped class table, 2 = double spread
    content_dynamic: bool = False          # TRUE scene changes: each UAV re-draws its content class over time
    content_dwell_ttis: int = 150          # Mean TTIs between scene changes when content_dynamic
    content_report_delay_ttis: int = 0     # The scheduler sees the content profile as of t - delay (0 = instantaneous)
    content_weight_power: float = 0.0      # PF/DQN + C3 baselines: weight_k *= (visible theta_k / theta_base)^p (the learners always use p = 1)

    # --- Simulation & Evaluation Horizons ---
    eval_steps: int = 1000                 # TTIs per evaluation run
    eval_seeds: Tuple[int, ...] = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
    switch_segment_ttis: int = 50          # Encoder segment length (TTIs) for the bitrate-switch metric
    warmup_ttis: int = 20                  # Initial transient TTIs excluded from steady stats

    # --- C2: Lightweight LSTM Channel Predictor Hyperparameters ---
    lstm_history: int = 8                  # H: Past delayed CQI frames observed
    lstm_hidden: int = 32                  # LSTM hidden state size
    lstm_lr: float = 3e-3                  # Adam learning rate for LSTM
    lstm_epochs: int = 20                  # Training epochs on LAWN trace dataset

    # --- Base Paper Outer Layer: Scalar-Action DQN Hyperparameters ---
    dqn_alpha_grid: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
    dqn_hidden: Tuple[int, int] = (256, 256)
    dqn_lr: float = 1e-3                   # Base Paper Table II learning rate
    dqn_gamma: float = 0.95                # Base Paper Table II discount factor
    dqn_batch_size: int = 64
    dqn_replay_capacity: int = 50_000
    dqn_replay_freq: int = 32              # Gradient step every N TTIs
    dqn_target_sync: int = 200             # Steps between target network copies
    dqn_episodes: int = 2000               # Base Paper Table II training episodes
    dqn_episode_steps: int = 2000          # TTIs per training episode
    dqn_eps_start: float = 1.0
    dqn_eps_end: float = 0.05
    dqn_eps_decay_episodes: int = 600      # Linear/exponential decay horizon
    rbar_floor: float = 0.12               # Floor on R_bar to avoid division by zero & RB hogging

    # --- Base Paper CQI Random-Walk Channel Parameters ---
    paper_qmin: int = 1
    paper_qmax_by_ring: Tuple[int, int, int, int] = (15, 11, 8, 5)  # 400/800/1200/1600 m
    paper_dq_rb_probs: Tuple[float, float, float] = (0.25, 0.50, 0.25)      # P(-1, 0, +1)
    paper_dq_common_probs: Tuple[float, float, float] = (0.20, 0.60, 0.20)  # P(-1, 0, +1)

    # --- C1 + C2: Proposed Per-UAV Attention PPO / SAC / TD3 Hyperparameters ---
    rl_algo: str = "ppo"                   # Continuous-alpha learner used by main.py: "ppo", "sac", "td3" or "ddpg"
    use_attention: bool = True             # C1 ablation: True (Attention) vs False (MLP)
    ppo_scalar_alpha: bool = False         # C1 baseline: scalar alpha_t instead of per-UAV
    ppo_embed_dim: int = 32                # Shared UAV encoder & attention width
    ppo_num_heads: int = 4                 # Multi-head self-attention heads
    ppo_alpha_max: float = 2.0             # Continuous action bound alpha_{t,k} in [0, alpha_max]
    ppo_lr: float = 1e-3                   # Actor-Critic Adam learning rate
    ppo_gamma: float = 0.95                # Discount factor
    ppo_gae_lambda: float = 0.90           # Generalized Advantage Estimation (GAE)
    ppo_clip_eps: float = 0.20             # PPO surrogate clipping epsilon
    ppo_entropy_coef: float = 0.003        # Exploration entropy bonus (0.015 kept alpha near 1.8)
    ppo_epochs: int = 4                    # Gradient epochs per rollout episode
    ppo_episodes: int = 1500               # Domain-randomized training episodes (>=1500)
    ppo_episode_steps: int = 120           # TTIs per PPO rollout
    ppo_outage_penalty: float = 0.2        # Initial Lagrangian outage penalty weight (1.25 over-penalised outage)
    ppo_fairness_bonus: float = 0.2        # Jain's fairness reward weight
    ppo_rich_state: bool = True            # C1: add gap-to-next-level / RBs-needed / outage / waste / marginal-gain / shortfall features
    ppo_credit: str = "mixed"              # C1 reward credit: "fleet", "own", or "mixed" (better per-UAV learning signal)
    ppo_per_uav_retention: float = 1.0    # Inference residual around the fleet mean alpha
    ppo_priority_gain: float = 0.5         # C1 bounded per-UAV priority exponent adjustment beta_{t,k} in [-gain, +gain] (0 = off)
    ppo_ref_mode: str = "pf"               # C1 reward baseline: "pf" (PF+C3) or "rr" (RR+C3)
    outer_interval: int = 5                # C1 two-timescale execution: run outer neural policy every L TTIs (O-RAN Near-RT/dApp split)
    lyap_outage_weight: float = 0.05       # C1 Lyapunov outage virtual-queue weight (used by Lyapunov-MU controller & optional RL shaping)
    lyap_aoi_weight: float = 0.05          # C1 Lyapunov AoI freshness weight
    lyap_target_outage: float = 0.15       # C1 target outage rate for Lyapunov virtual queue drift

    # --- C2: Channel Predictor Switch ---
    use_predictor: bool = True             # C2 on/off switch
    predictor_type: str = "lstm"           # "gru", "ridge", "lstm", or "transformer"
    predictor_horizon: int = 3             # P: future TTIs predicted from the last H reports
    predictor_in_weights: bool = True      # Feed predictions into inner-layer weights
    predictor_train_diverse: bool = True   # C2: train across speeds / altitudes / CQI delays / noise levels (False = single default condition)
    predictor_train_episodes: int = 0      # C2 training episodes (0 = auto: 12 for gru/ridge diverse, else 4)
    predictor_mae_calibration: bool = False  # Experimental: MAE gain and uncertainty calibration
    predictor_guarded_calibration: bool = False  # Validate forecast gain on a separate episode
    predictor_uncertainty_k: float = 0.5   # C2 conservative uncertainty margin on upward CQI corrections (0 = off)
    predictor_up_gain: float = 0.30        # C2 upward CQI correction scale (conservative to avoid BLER spikes)
    predictor_down_gain: float = 0.85      # C2 downward CQI correction scale (proactive fade protection)
    predictor_multistep_blend: float = 0.25 # C2 blend of h=1..P-1 future trend into planning forecast
    conformal_enabled: bool = True         # C2 online Adaptive Conformal Inference (ACI) safety margin wrapper
    conformal_target_miscoverage: float = 0.15  # C2 target overshoot miscoverage rate (1 - coverage = 0.15 -> 85% safe)
    conformal_lr: float = 0.02             # C2 ACI step size for online quantile adaptation
    conformal_window: int = 40             # C2 sliding calibration window (TTIs)
    trust_threshold: float = 3.0           # C2 prediction-residual anomaly threshold (CQI units) for trust scoring

    # --- C3: Bitrate-Aware Inner Layer Hyperparameters ---
    enable_repair: bool = True             # C3 repair on/off switch
    rbg_size: int = 1                      # Contiguous RB-group size (1 = per-RB, 2/4 = RBG)
    bitrate_hysteresis_mbps: float = 0.0   # Hysteresis threshold to reduce bitrate switches/s
    var_penalty: float = 0.08              # Adaptive signal variance filter penalty
    distance_boost: float = 0.30           # Mild edge compensation factor
    content_marginal_c3: bool = True       # C4: use marginal quality gain (theta / r_bar) & Q_min shortfall in C3 priority/swap

    # --- C4: Outage / Minimum-Quality Lagrangian Constraint & Mission QoE ---
    outage_target: float = 0.10            # Target fleet outage ratio
    lagrangian_lr: float = 0.05            # Online dual ascent step size (lambda_outage and lambda_quality)
    shortfall_target: float = 0.02         # Tolerated mean per-UAV shortfall below Q_min (dual ascent set point)
    min_quality_threshold: float = 2.0     # Minimum sliding-window quality target per UAV
    quality_priority_gain: float = 0.75    # C4 boost for visible quality below Q_min
    content_mission_priority: bool = False  # Experimental: weight by reported content class
    mission_weight_high: float = 2.0       # C4 task-importance weight for High-complexity / critical UAVs
    mission_weight_med: float = 1.0        # C4 task-importance weight for Medium-complexity UAVs
    mission_weight_low: float = 0.7        # C4 task-importance weight for Low-complexity UAVs
    aoi_max_ms: float = 10.0               # C4 reference AoI ceiling for normalized freshness reporting
    hysteresis_up_ttis: int = 1            # C4 asymmetric step-up hysteresis (1 = off; >1 requires H consecutive TTIs before stepping up)

    # --- C5: Link Adaptation (EESM + OLLA) ---
    eesm_mcs: bool = True                  # EESM effective-SINR MCS selection
    eesm_beta: float = 1.5                 # EESM calibration parameter
    olla_enabled: bool = True              # Outer-loop link adaptation targeting 10% BLER
    olla_target_bler: float = 0.10         # Target BLER (10%)
    olla_step_up: float = 0.10             # OLLA SINR offset step-up on ACK (dB)

    def discrete_bitrates(self, step_mbps: Optional[float] = None) -> np.ndarray:
        """Build ordered discrete video bitrate ladder {c_1, ..., c_S} in Mbps."""
        step = self.bitrate_step_mbps if step_mbps is None else step_mbps
        grid = np.arange(step, self.max_bitrate_mbps + 1e-6, step, dtype=float)
        return np.round(grid, 4)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        return asdict(self)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for full deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_config_json(cfg: SimConfig, output_dir: Path, extra: Optional[Dict[str, Any]] = None) -> Path:
    """Write SimConfig and seed metadata to <output_dir>/config.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg.to_dict(),
    }
    if extra:
        payload.update(extra)
    out_path = output_dir / "config.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out_path
