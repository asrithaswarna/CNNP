"""Backward-compatible re-export shim for the refactored `uav_opt` package."""

from uav_opt.agents import (
    AttentionActorCritic,
    AttentionPPOAgent,
    BasePaperDQNAgent,
    ChannelPredictorLSTM,
    DQNNetwork,
    FastSelfAttention,
    predict_cqi_horizon,
    predict_cqi_sequence,
    train_attention_ppo,
    train_base_dqn,
    train_cqi_predictor,
)
from uav_opt.channel_a2g import ChannelEpisode, LAWNChannelSimulator
from uav_opt.channel_paper import PaperChannelSimulator
from uav_opt.config import SimConfig, save_config_json, set_global_seed
from uav_opt.experiments import run_multi_seed_benchmark, run_scalability_and_ablation
from uav_opt.inner_base import inner_layer_base
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import compute_mcs_and_video_rate, single_uav_rate
from uav_opt.metrics import jain_fairness_index
from uav_opt.plots import export_results_csvs, generate_all_figures
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.tables import (
    CQI_SE_TABLE,
    CQI_SE_TUPLE,
    CQI_SINR_THRESHOLDS,
    DISTANCES_M,
    MCS_SE_TABLE,
    MCS_SE_TUPLE,
    VIDEO_COMPLEXITY_PROFILES,
)
from uav_opt.video import assign_uav_video_classes, compute_video_quality

__all__ = [
    "SimConfig",
    "set_global_seed",
    "save_config_json",
    "CQI_SE_TABLE",
    "CQI_SE_TUPLE",
    "MCS_SE_TABLE",
    "MCS_SE_TUPLE",
    "CQI_SINR_THRESHOLDS",
    "VIDEO_COMPLEXITY_PROFILES",
    "DISTANCES_M",
    "ChannelEpisode",
    "LAWNChannelSimulator",
    "PaperChannelSimulator",
    "assign_uav_video_classes",
    "compute_video_quality",
    "compute_mcs_and_video_rate",
    "single_uav_rate",
    "jain_fairness_index",
    "inner_layer_base",
    "inner_layer_bitrate_aware",
    "ChannelPredictorLSTM",
    "train_cqi_predictor",
    "predict_cqi_sequence",
    "predict_cqi_horizon",
    "DQNNetwork",
    "BasePaperDQNAgent",
    "train_base_dqn",
    "FastSelfAttention",
    "AttentionActorCritic",
    "AttentionPPOAgent",
    "train_attention_ppo",
    "evaluate_scheduler",
    "run_multi_seed_benchmark",
    "run_scalability_and_ablation",
    "export_results_csvs",
    "generate_all_figures",
]
