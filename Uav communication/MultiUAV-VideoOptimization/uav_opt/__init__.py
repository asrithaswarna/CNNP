"""Multi-UAV Video Surveillance Optimization Package (Base Paper + C1-C5 Extensions)."""

from uav_opt.config import SimConfig, save_config_json, set_global_seed
from uav_opt.tables import (
    CQI_SE_TABLE,
    CQI_SE_TUPLE,
    CQI_SINR_THRESHOLDS,
    DISTANCES_M,
    MCS_SE_TABLE,
    MCS_SE_TUPLE,
    VIDEO_COMPLEXITY_PROFILES,
)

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
]
