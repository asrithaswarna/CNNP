"""Link Layer: MCS Selection, Discrete Bitrate Mapping, Uplink Power Cap, BLER & HARQ."""

from __future__ import annotations

from bisect import bisect_right
from typing import List, Optional, Sequence, Tuple

import numpy as np

from uav_opt.tables import MCS_SE_TABLE, MCS_SE_TUPLE, _MCS_BIN_LO


def apply_uplink_power_cap(
    r_cqi_true: np.ndarray,
    x_alloc: np.ndarray,
    power_ref_rbs: float = 4.0,
) -> np.ndarray:
    """Scale true per-RB capacity when a UAV's allocated RBs exceed the power-cap reference."""
    n_rb = np.sum(x_alloc, axis=1)
    scale = np.where(n_rb > power_ref_rbs, power_ref_rbs / np.maximum(n_rb, 1.0), 1.0)
    if np.all(scale >= 0.999999):
        return r_cqi_true
    # Shannon-consistent scaling: log2(1 + scale * (2^r - 1))
    snr_lin = np.maximum(np.power(2.0, r_cqi_true) - 1.0, 0.0)
    return np.log2(1.0 + scale[:, None] * snr_lin)


def eesm_effective_se(
    r_cqi_obs: np.ndarray,
    x_alloc: np.ndarray,
    beta_eesm: float = 1.5,
) -> np.ndarray:
    """Compute EESM effective spectral efficiency per UAV over allocated RBs.

    Converts per-RB spectral efficiency r_n to linear SINR gamma_n = 2^r_n - 1,
    averages exp(-gamma_n / beta), and maps back: se_eff = log2(1 - beta * ln(mean_exp)).
    """
    K = x_alloc.shape[0]
    num_rbs = np.sum(x_alloc, axis=1)
    gamma_rb = np.maximum(np.power(2.0, r_cqi_obs) - 1.0, 0.0)
    exp_term = np.exp(-gamma_rb / max(beta_eesm, 0.1)) * x_alloc
    mean_exp = np.divide(
        np.sum(exp_term, axis=1),
        num_rbs,
        out=np.ones(K, dtype=float),
        where=num_rbs > 0,
    )
    gamma_eff = np.maximum(-beta_eesm * np.log(np.clip(mean_exp, 1e-12, 1.0)), 0.0)
    return np.where(num_rbs > 0, np.log2(1.0 + gamma_eff), 0.0)


def apply_olla_to_se(eff_se: np.ndarray, olla_offsets_db: np.ndarray) -> np.ndarray:
    """Shift spectral efficiency using SINR-domain OLLA offset (in dB)."""
    scale = np.power(10.0, olla_offsets_db * 0.1)
    snr_lin = np.maximum(np.power(2.0, eff_se) - 1.0, 0.0)
    se_adj = np.log2(1.0 + scale * snr_lin)
    return np.where(eff_se > 0.0, se_adj, 0.0)


class OLLAController:
    """Outer-Loop Link Adaptation (OLLA) maintaining per-UAV SINR offset (dB) for target BLER."""

    def __init__(
        self,
        num_uavs: int,
        target_bler: float = 0.10,
        step_up: float = 0.10,
        min_offset: float = -4.0,
        max_offset: float = 3.0,
    ) -> None:
        self.K = num_uavs
        self.target_bler = float(np.clip(target_bler, 0.01, 0.50))
        self.step_up = float(step_up)
        self.step_down = self.step_up * (1.0 - self.target_bler) / self.target_bler
        self.min_offset = float(min_offset)
        self.max_offset = float(max_offset)
        self.offsets = np.zeros(num_uavs, dtype=float)

    def update(self, bler: np.ndarray, active_mask: np.ndarray, rng: Optional[np.random.Generator] = None) -> None:
        """Update per-UAV SINR offset (dB) from ACK/NACK feedback (or expected BLER step)."""
        for k in range(self.K):
            if not active_mask[k]:
                continue
            bl = float(bler[k])
            if rng is not None:
                nack = rng.random() < bl
                delta = -self.step_down if nack else self.step_up
            else:
                delta = (1.0 - bl) * self.step_up - bl * self.step_down
            self.offsets[k] = float(np.clip(self.offsets[k] + delta, self.min_offset, self.max_offset))


def compute_mcs_and_video_rate(
    x_alloc: np.ndarray,
    r_cqi_obs: np.ndarray,
    bitrates_avail: np.ndarray,
    rb_bandwidth_mhz: float = 0.180,
    r_cqi_true: Optional[np.ndarray] = None,
    bler_steepness: float = 4.5,
    uplink_power_cap: bool = False,
    power_ref_rbs: float = 4.0,
    eesm_mcs: bool = False,
    eesm_beta: float = 1.5,
    olla_offsets: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Base Paper Eq. (8), (12), (31), (33) + EESM, OLLA, Power Cap & BLER (C5)."""
    K = x_alloc.shape[0]
    num_rbs = np.sum(x_alloc, axis=1)
    R_cqi_obs = np.sum(x_alloc * r_cqi_obs, axis=1) * rb_bandwidth_mhz

    if eesm_mcs:
        eff_se = eesm_effective_se(r_cqi_obs, x_alloc, beta_eesm=eesm_beta)
    else:
        eff_se = np.divide(
            R_cqi_obs / rb_bandwidth_mhz,
            num_rbs,
            out=np.zeros(K, dtype=float),
            where=num_rbs > 0,
        )
    if olla_offsets is not None:
        eff_se = apply_olla_to_se(eff_se, olla_offsets)

    mcs_idx = np.searchsorted(MCS_SE_TABLE, eff_se + 1e-9, side="right") - 1
    r_mcs_sel = np.where((num_rbs > 0) & (mcs_idx >= 0), MCS_SE_TABLE[np.maximum(mcs_idx, 0)], 0.0)
    R_mcs_k = r_mcs_sel * num_rbs * rb_bandwidth_mhz

    v_idx = np.searchsorted(bitrates_avail, R_mcs_k + 1e-9, side="right") - 1
    R_v_nom = np.where((num_rbs > 0) & (v_idx >= 0), bitrates_avail[np.maximum(v_idx, 0)], 0.0)

    if r_cqi_true is None:
        return R_cqi_obs, R_mcs_k, R_v_nom, np.zeros(K, dtype=float)

    r_true_eff = (
        apply_uplink_power_cap(r_cqi_true, x_alloc, power_ref_rbs=power_ref_rbs)
        if uplink_power_cap
        else r_cqi_true
    )

    R_cqi_true = np.sum(x_alloc * r_true_eff, axis=1) * rb_bandwidth_mhz
    overload_ratio = np.divide(
        np.maximum(R_mcs_k - R_cqi_true, 0.0),
        np.maximum(R_cqi_true, 0.05),
        out=np.zeros(K, dtype=float),
        where=R_mcs_k > 0,
    )
    bler = np.where(
        overload_ratio > 1e-6,
        1.0 / (1.0 + np.exp(-bler_steepness * (overload_ratio - 0.15))),
        0.0,
    )
    R_v_eff = R_v_nom * (1.0 - bler)
    return R_cqi_obs, R_mcs_k, R_v_eff, bler


class HARQTracker:
    """Per-UAV HARQ Chase-Combining Retransmission & Latency/Buffer Tracker."""

    def __init__(
        self,
        num_uavs: int,
        max_retx: int = 3,
        rtt_ttis: int = 4,
        chase_gain: float = 0.5,
        tti_ms: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.K = num_uavs
        self.max_retx = max_retx
        self.rtt_ttis = max(1, rtt_ttis)
        self.chase_gain = chase_gain
        self.tti_ms = tti_ms
        self.rng = np.random.default_rng(seed)
        # Each entry: [due_t, retx_count, rate_mbps, base_bler, tx_t, rbs_used]
        self.queues: List[List[Tuple[int, int, float, float, int, int]]] = [[] for _ in range(num_uavs)]
        self.latencies_ms: List[float] = []
        self.buffer_counts: List[int] = []
        self.total_tx = 0
        self.total_drops = 0

    def due_rbs(self, t: int) -> int:
        """RBs needed at TTI t by retransmissions due now (each repeats its block's original RB count)."""
        return int(sum(rbs for q in self.queues for due_t, _, _, _, _, rbs in q if due_t == t))

    def step(self, t: int, r_v_nom: np.ndarray, bler: np.ndarray, rbs: Optional[np.ndarray] = None) -> np.ndarray:
        """Advance HARQ by one TTI; returns effective delivered bitrate per UAV.

        `rbs` is the number of RBs each UAV's new block used this TTI; a retransmission re-uses that count.
        """
        delivered = np.zeros(self.K, dtype=float)
        draws = self.rng.random(self.K)

        for k in range(self.K):
            # 1. Process due HARQ retransmissions
            if self.queues[k]:
                remaining: List[Tuple[int, int, float, float, int, int]] = []
                for due_t, retx, rate, base_bl, tx_t, n_rb in self.queues[k]:
                    if due_t == t:
                        eff_bl = base_bl * (self.chase_gain ** retx)
                        if self.rng.random() >= eff_bl:
                            delivered[k] += rate
                            self.latencies_ms.append((t - tx_t + 1) * self.tti_ms)
                        elif retx < self.max_retx:
                            remaining.append((t + self.rtt_ttis, retx + 1, rate, base_bl, tx_t, n_rb))
                        else:
                            self.total_drops += 1
                    else:
                        remaining.append((due_t, retx, rate, base_bl, tx_t, n_rb))
                self.queues[k] = remaining

            # 2. New packet transmission at TTI t
            rv = float(r_v_nom[k])
            if rv > 0.0:
                self.total_tx += 1
                bl = float(bler[k])
                if draws[k] >= bl:
                    delivered[k] += rv
                    self.latencies_ms.append(self.tti_ms)
                else:
                    self.queues[k].append((t + self.rtt_ttis, 1, rv, bl, t, int(rbs[k]) if rbs is not None else 0))

        self.buffer_counts.append(sum(len(q) for q in self.queues))
        return delivered

    def summary(self) -> Tuple[float, float, float]:
        """Return (p95_latency_ms, mean_buffer_pkts, harq_drop_rate)."""
        p95_lat = float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0
        mean_buf = float(np.mean(self.buffer_counts)) if self.buffer_counts else 0.0
        drop_rate = float(self.total_drops / max(self.total_tx, 1))
        return p95_lat, mean_buf, drop_rate


def single_uav_rate(
    cqi_se_sum: float,
    rb_count: int,
    bitrates_tuple: Sequence[float],
    rb_bw: float = 0.180,
) -> Tuple[float, float]:
    """O(log |MCS|) single-UAV MCS & discrete video bitrate lookup via bisect."""
    if rb_count <= 0:
        return 0.0, 0.0
    avg_se = cqi_se_sum / rb_count
    b = int(avg_se * 32.0)
    if b >= 199:
        m_idx = 27
    else:
        m_idx = _MCS_BIN_LO[b]
        while m_idx < 27 and MCS_SE_TUPLE[m_idx + 1] <= avg_se + 1e-9:
            m_idx += 1
    if m_idx < 0:
        return 0.0, 0.0
    r_mcs = MCS_SE_TUPLE[m_idx] * rb_count * rb_bw
    v_idx = bisect_right(bitrates_tuple, r_mcs + 1e-9) - 1
    r_v = bitrates_tuple[v_idx] if v_idx >= 0 else 0.0
    return r_mcs, r_v
