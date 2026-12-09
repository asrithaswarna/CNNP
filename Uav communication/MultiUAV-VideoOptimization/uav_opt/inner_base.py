"""Base Paper Inner Layer RRM (Eq. 29-33): Greedy Weighted SE Assignment + Uniform MCS."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from uav_opt.link import compute_mcs_and_video_rate
from uav_opt.tables import CQI_SE_TABLE


def inner_layer_base(
    cqi_obs_t: np.ndarray,
    weights_k: np.ndarray,
    bitrates_avail: np.ndarray,
    rb_bandwidth_mhz: float = 0.180,
    cqi_true_t: Optional[np.ndarray] = None,
    bler_steepness: float = 4.5,
    uplink_power_cap: bool = False,
    power_ref_rbs: float = 4.0,
    eesm_mcs: bool = False,
    eesm_beta: float = 1.5,
    olla_offsets: Optional[np.ndarray] = None,
    rbg_size: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Base Paper Inner Layer (Eq. 29-33): Greedy weighted SE assignment + uniform MCS."""
    K, N = cqi_obs_t.shape
    r_cqi_obs = CQI_SE_TABLE[cqi_obs_t]
    r_cqi_true = CQI_SE_TABLE[cqi_true_t] if cqi_true_t is not None else None

    weighted_se = weights_k[:, None] * r_cqi_obs
    x_tk = np.zeros((K, N), dtype=int)
    if rbg_size > 1:
        for g0 in range(0, N, rbg_size):
            g1 = min(N, g0 + rbg_size)
            w_k = int(np.argmax(np.sum(weighted_se[:, g0:g1], axis=1)))
            x_tk[w_k, g0:g1] = 1
    else:
        winners = np.argmax(weighted_se, axis=0)
        x_tk[winners, np.arange(N)] = 1

    R_cqi, R_mcs, R_v, bler = compute_mcs_and_video_rate(
        x_tk,
        r_cqi_obs,
        bitrates_avail,
        rb_bandwidth_mhz,
        r_cqi_true=r_cqi_true,
        bler_steepness=bler_steepness,
        uplink_power_cap=uplink_power_cap,
        power_ref_rbs=power_ref_rbs,
        eesm_mcs=eesm_mcs,
        eesm_beta=eesm_beta,
        olla_offsets=olla_offsets,
    )
    return x_tk, R_cqi, R_mcs, R_v, bler
