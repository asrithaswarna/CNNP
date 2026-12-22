"""Contribution C3: Bitrate-Aware Inner-Layer RRM Repair."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Dict, List, Optional, Tuple

import numpy as np

from uav_opt.link import apply_olla_to_se, compute_mcs_and_video_rate, single_uav_rate
from uav_opt.tables import CQI_SE_TABLE, CQI_SE_TUPLE, MCS_SE_TUPLE, _CQI_IDX_ROW, _CQI_SE_DIFF, _MCS_BIN_LO, get_bitrate_meta

_RB_ARANGE_CACHE: Dict[int, np.ndarray] = {}
_UAV_ARANGE_CACHE: Dict[int, np.ndarray] = {}
_single_uav_rate = single_uav_rate
_get_bitrate_meta = get_bitrate_meta

def _capped_winners(w_rb: np.ndarray, quota: int) -> np.ndarray:
    """Greedy RB owner assignment with at most `quota` RBs per UAV (highest weighted values first)."""
    K, N = w_rb.shape
    order = np.argsort(-w_rb, axis=None, kind="stable").tolist()
    owner = np.full(N, -1, dtype=int)
    count = [0] * K
    left = N
    for flat in order:
        k, n = divmod(flat, N)
        if owner[n] < 0 and count[k] < quota:
            owner[n] = k
            count[k] += 1
            left -= 1
            if left == 0:
                break
    return owner


def inner_layer_bitrate_aware(
    cqi_obs_t: np.ndarray,
    weights_k: np.ndarray,
    uav_distances: np.ndarray,
    theta_k: np.ndarray,
    beta_k: np.ndarray,
    R_v_hist: np.ndarray,
    t: int,
    bitrates_avail: np.ndarray,
    rb_bandwidth_mhz: float = 0.180,
    window_size: int = 10,
    var_penalty: float = 0.08,
    distance_boost: float = 0.30,
    pred_cqi_mean: Optional[np.ndarray] = None,
    cqi_true_t: Optional[np.ndarray] = None,
    enable_repair: bool = True,
    obs_mean_cqi: Optional[np.ndarray] = None,
    prev_sum_k: Optional[np.ndarray] = None,
    bler_steepness: float = 4.5,
    cqi_backoff: float = 0.0,
    uplink_power_cap: bool = False,
    power_ref_rbs: float = 4.0,
    eesm_mcs: bool = False,
    eesm_beta: float = 1.5,
    olla_offsets: Optional[np.ndarray] = None,
    rbg_size: int = 1,
    max_bundle: int = 5,
    starved_bonus: float = 1.25,
    swap_starved: int = 4,
    swap_donors: int = 2,
    polish_iters: int = 0,
    init_owner: Optional[np.ndarray] = None,
    seed_rr_frac: float = 0.0,
    rb_cap_factor: float = 0.0,
    pred_cqi_std: Optional[np.ndarray] = None,
    pred_uncertainty_k: float = 0.5,
    pred_up_gain: float = 0.30,
    pred_down_gain: float = 0.80,
    content_marginal_c3: bool = False,
    min_quality_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C3 Bitrate-Aware Inner Layer: Variance Filter + Slack Reclaim + Knapsack Bundling.

    Guarantees:
      - Strict feasibility: sum_k x_{t,k,n} = 1, R^{MCS} <= R^{CQI}, R^V <= R^{MCS}.
      - Planned (nominal-rate) fleet quality never below plain greedy: a guard falls back to greedy.
        This is a statement about the planning rates; with HARQ/BLER the realised quality can differ.
      - RBG granularity (rbg_size > 1) is respected by skipping repair, because the repair stages
        move single RBs and would break the group constraint.

    Stages: 0 greedy per-RB winner, 1 slack reclaim, 2 knapsack bundling of freed RBs,
    3 donor-to-starved swap, 4 optional single-RB polish (off by default: +0.1-0.2% quality for ~2x time).
    Complexity per TTI: O(K*N) for stage 0/1, O(K*F*max_bundle) for stage 2, and
    O(swap_starved*swap_donors + polish_iters*K^2) rate evaluations for stages 3-4.
    """
    if rbg_size > 1:
        enable_repair = False
    K, N = cqi_obs_t.shape
    k_idx = _UAV_ARANGE_CACHE.get(K)
    if k_idx is None:
        k_idx = np.arange(K, dtype=int)[:, None]
        _UAV_ARANGE_CACHE[K] = k_idx
    n_idx_arr = _RB_ARANGE_CACHE.get(N)
    if n_idx_arr is None:
        n_idx_arr = np.arange(N, dtype=int)
        _RB_ARANGE_CACHE[N] = n_idx_arr

    # Channel calibration via (K, 16) LUT instead of interpolating all (K, N) entries
    if pred_cqi_mean is not None or cqi_backoff != 0.0:
        obs_mean = cqi_obs_t.mean(axis=1) if obs_mean_cqi is None else obs_mean_cqi
        if pred_cqi_mean is not None:
            raw_delta = np.clip(pred_cqi_mean - obs_mean, -3.0, 3.0)
            if pred_cqi_std is not None:
                conf = 1.0 / (1.0 + np.square(pred_cqi_std))
                adj_up = np.maximum(raw_delta - pred_uncertainty_k * pred_cqi_std, 0.0) * pred_up_gain * conf
            else:
                adj_up = np.maximum(raw_delta, 0.0) * pred_up_gain
            adj_dn = np.minimum(raw_delta, 0.0) * pred_down_gain
            adj = np.clip(adj_up + adj_dn, -1.5, 1.0)
        else:
            adj = np.zeros(K)
        c_lut = np.clip(_CQI_IDX_ROW + (adj - cqi_backoff)[:, None], 1.0, 14.999999)
        i0 = c_lut.astype(int)
        se_lut = CQI_SE_TABLE[i0] + (c_lut - i0) * _CQI_SE_DIFF[i0]
        r_cqi_plan = se_lut[k_idx, cqi_obs_t]
    else:
        se_lut = np.broadcast_to(CQI_SE_TABLE, (K, 16))
        r_cqi_plan = CQI_SE_TABLE[cqi_obs_t]

    # Incorporate OLLA offset into planning LUT so Stage 1/2/3 match actual MCS selection
    if olla_offsets is not None:
        se_lut_eff = apply_olla_to_se(se_lut, olla_offsets[:, None])
        r_cqi_eff = se_lut_eff[k_idx, cqi_obs_t]
    else:
        se_lut_eff = se_lut
        r_cqi_eff = r_cqi_plan

    # Adaptive variance filter & distance-compensated weights evaluated on (K, 16) LUT
    mean_se_1d = r_cqi_eff.sum(axis=1) * (1.0 / N)
    eff_lut = np.maximum(se_lut_eff - var_penalty * np.abs(se_lut_eff - mean_se_1d[:, None]), 0.05)
    d_max = float(uav_distances.max())
    if d_max < 1.0:
        d_max = 1.0
    dist_factor = 1.0 + distance_boost * ((uav_distances * (1.0 / d_max)) ** 2)
    w_lut = eff_lut * (weights_k * dist_factor)[:, None]
    if rbg_size > 1:
        w_rb = w_lut[k_idx, cqi_obs_t]
        winners = np.empty(N, dtype=int)
        for g0 in range(0, N, rbg_size):
            g1 = min(N, g0 + rbg_size)
            winners[g0:g1] = int(np.argmax(np.sum(w_rb[:, g0:g1], axis=1)))
    else:
        winners = np.argmax(w_lut[k_idx, cqi_obs_t], axis=0)
    if init_owner is None and rb_cap_factor > 0.0 and rbg_size <= 1:
        # Bounded per-UAV share: no UAV may take more than ceil(rb_cap_factor * N / K) RBs. Without a cap the
        # weighted argmax lets a few UAVs hog the band (PF outage ~43 percent); the cap keeps the weighted,
        # channel-aware choice of WHICH RBs each UAV gets.
        winners = _capped_winners(w_lut[k_idx, cqi_obs_t], int(math.ceil(max(rb_cap_factor, 1.0) * N / K)))
    if init_owner is not None:
        # Start the repair from an externally chosen allocation (e.g. Round Robin) instead of the weighted argmax
        winners = np.asarray(init_owner, dtype=int)
    elif seed_rr_frac > 0.0 and rbg_size <= 1:
        # Hybrid start: an evenly interleaved fraction of RBs goes to the rotating Round-Robin owner (a guaranteed
        # share per UAV), the rest to the weighted argmax. A scalar/per-UAV alpha alone cannot express this equal split.
        f = min(float(seed_rr_frac), 1.0)
        rr_owner = (t * N + n_idx_arr) % K
        take_rr = ((n_idx_arr + 1) * f).astype(int) > (n_idx_arr * f).astype(int)
        winners = np.where(take_rr, rr_owner, winners)
    winners_list = winners.tolist()

    if not enable_repair:
        x_tk = np.zeros((K, N), dtype=int)
        x_tk[winners, n_idx_arr] = 1
        r_cqi_true = CQI_SE_TABLE[cqi_true_t] if cqi_true_t is not None else None
        R_cqi, R_mcs, R_v, bler = compute_mcs_and_video_rate(
            x_tk, r_cqi_plan, bitrates_avail, rb_bandwidth_mhz,
            r_cqi_true=r_cqi_true, bler_steepness=bler_steepness,
            uplink_power_cap=uplink_power_cap, power_ref_rbs=power_ref_rbs,
            eesm_mcs=eesm_mcs, eesm_beta=eesm_beta, olla_offsets=olla_offsets,
        )
        return x_tk, R_cqi, R_mcs, R_v, bler

    bt_tup, num_bt, is_unif, inv_step = _get_bitrate_meta(bitrates_avail)
    mcs_se_tup = MCS_SE_TUPLE
    mcs_bins = _MCS_BIN_LO

    def _fast_rate(cqi_sum: float, cnt: int) -> Tuple[float, float]:
        if cnt <= 0:
            return 0.0, 0.0
        avg_se = cqi_sum / cnt
        b = int(avg_se * 32.0)
        if b >= 199:
            mi = 27
        else:
            mi = mcs_bins[b]
            while mi < 27 and mcs_se_tup[mi + 1] <= avg_se + 1e-9:
                mi += 1
        if mi < 0:
            return 0.0, 0.0
        rm = mcs_se_tup[mi] * cnt * rb_bandwidth_mhz
        if is_unif:
            vi = int((rm + 1e-9) * inv_step) - 1
            if vi >= num_bt:
                vi = num_bt - 1
            elif vi >= 0 and bt_tup[vi] > rm + 1e-9:
                vi -= 1
            while vi + 1 < num_bt and bt_tup[vi + 1] <= rm + 1e-9:
                vi += 1
        else:
            vi = bisect_right(bt_tup, rm + 1e-9) - 1
        return rm, (bt_tup[vi] if vi >= 0 else 0.0)

    r_cqi_list: List[List[float]] = r_cqi_eff.tolist()

    # Single-pass accumulation in pure Python lists (avoids (K, N) matrix multiplications)
    alloc_lists: List[List[int]] = [[] for _ in range(K)]
    rb_counts: List[int] = [0] * K
    cqi_sums: List[float] = [0.0] * K
    for n_idx_rb, k_w in enumerate(winners_list):
        alloc_lists[k_w].append(n_idx_rb)
        rb_counts[k_w] += 1
        cqi_sums[k_w] += r_cqi_list[k_w][n_idx_rb]

    R_mcs: List[float] = [0.0] * K
    R_v: List[float] = [0.0] * K
    for k in range(K):
        if rb_counts[k] > 0:
            R_mcs[k], R_v[k] = _fast_rate(cqi_sums[k], rb_counts[k])
    rv_greedy = list(R_v)

    # --------------------------------------------------------------------------
    # STAGE 1: Agile Quantization Slack Reclaim (Pruning Pure Waste R^{MCS} - R^V)
    # --------------------------------------------------------------------------
    free_rbs: List[int] = []
    for k in range(K):
        alloc_n = alloc_lists[k]
        if not alloc_n:
            continue
        if R_v[k] <= 0.0:
            # Stranded RBs failing to reach c_1 -> reclaim all into agile pool
            free_rbs.extend(alloc_n)
            alloc_lists[k] = []
            rb_counts[k] = 0
            cqi_sums[k] = 0.0
            R_mcs[k] = 0.0
        elif len(alloc_n) > 1:
            row_k = r_cqi_list[k]
            if (R_mcs[k] - R_v[k]) < min(row_k[idx] for idx in alloc_n) * rb_bandwidth_mhz * 0.5:
                continue
            alloc_n.sort(key=row_k.__getitem__)
            kept_idx = 0
            rv_k_target = R_v[k] - 1e-9
            best_mi = -1
            for idx_pos, n_cand in enumerate(alloc_n):
                if rb_counts[k] <= 1:
                    break
                new_cnt = rb_counts[k] - 1
                new_sum = cqi_sums[k] - row_k[n_cand]
                if new_sum * rb_bandwidth_mhz < rv_k_target:
                    break
                avg_se = new_sum / new_cnt
                b_m = int(avg_se * 32.0)
                if b_m >= 199:
                    mi = 27
                else:
                    mi = mcs_bins[b_m]
                    while mi < 27 and mcs_se_tup[mi + 1] <= avg_se + 1e-9:
                        mi += 1
                if mi >= 0 and mcs_se_tup[mi] * new_cnt * rb_bandwidth_mhz >= rv_k_target:
                    rb_counts[k] = new_cnt
                    cqi_sums[k] = new_sum
                    best_mi = mi
                    free_rbs.append(n_cand)
                    kept_idx = idx_pos + 1
                else:
                    break
            if kept_idx > 0:
                R_mcs[k] = mcs_se_tup[best_mi] * rb_counts[k] * rb_bandwidth_mhz
                alloc_lists[k] = alloc_n[kept_idx:]

    # Precompute sliding window history sum for fast marginal quality evaluation
    start_idx = max(0, t - window_size + 1)
    if prev_sum_k is not None:
        prev_sum_arr = prev_sum_k
    elif t > 0:
        prev_sum_arr = np.sum(R_v_hist[start_idx:t, :], axis=0)
    else:
        prev_sum_arr = np.zeros(K, dtype=float)
    win_len = float(t - start_idx + 1)
    prev_sum_list: Optional[List[float]] = None
    log_bw_list: Optional[List[float]] = None
    theta_list: Optional[List[float]] = None

    def _uav_q(k_idx: int, rv_val: float) -> float:
        nonlocal prev_sum_list, log_bw_list, theta_list
        if prev_sum_list is None:
            prev_sum_list = prev_sum_arr.tolist()
            theta_list = theta_k.tolist()
            log_bw_list = [math.log10(b_i / win_len) for b_i in beta_k.tolist()]
        tot = prev_sum_list[k_idx] + rv_val  # type: ignore[index]
        if tot <= 1e-9:
            return 0.0
        v = theta_list[k_idx] * (math.log10(tot) + log_bw_list[k_idx])  # type: ignore[index]
        return v if v > 0.0 else 0.0

    # --------------------------------------------------------------------------
    # STAGE 2: Fast Marginal-Utility Knapsack Bundling
    # --------------------------------------------------------------------------
    q_curr: Optional[List[float]] = None
    if free_rbs:
        free_bool = [False] * N
        for n_r in free_rbs:
            free_bool[n_r] = True
        F = len(free_rbs)
        scale_bw = beta_k / win_len
        rv_arr = np.asarray(R_v, dtype=float)
        tot_curr = prev_sum_arr + rv_arr
        q_curr_arr = np.zeros(K, dtype=float)
        pos_c = tot_curr > 1e-9
        if np.any(pos_c):
            q_curr_arr[pos_c] = np.maximum(theta_k[pos_c] * np.log10(tot_curr[pos_c] * scale_bw[pos_c]), 0.0)
        q_curr = q_curr_arr.tolist()

        if is_unif:
            next_idxs = []
            for rv_v in R_v:
                ni = int((rv_v + 1e-9) * inv_step)
                if ni > num_bt:
                    ni = num_bt
                elif ni > 0 and bt_tup[ni - 1] > rv_v + 1e-9:
                    ni -= 1
                while ni < num_bt and bt_tup[ni] <= rv_v + 1e-9:
                    ni += 1
                next_idxs.append(ni)
        else:
            next_idxs = [bisect_right(bt_tup, rv_v + 1e-9) for rv_v in R_v]

        next_tc = np.array([bt_tup[ni] if ni < num_bt else 0.0 for ni in next_idxs], dtype=float)
        tot_next = prev_sum_arr + next_tc
        q_next_arr = np.zeros(K, dtype=float)
        pos_n = (next_tc > 0.0) & (tot_next > 1e-9)
        if np.any(pos_n):
            q_next_arr[pos_n] = np.maximum(theta_k[pos_n] * np.log10(tot_next[pos_n] * scale_bw[pos_n]), 0.0)
        dq_vec = [
            float(q_next_arr[k] - q_curr[k]) if next_idxs[k] < num_bt else 0.0
            for k in range(K)
        ]

        inv_bw_needed = 1.0 / rb_bandwidth_mhz
        row_max_free = r_cqi_eff[:, free_rbs].max(axis=1).tolist()
        cand_lists: List[Optional[List[int]]] = [None] * K
        skip_k = [False] * K
        for pass_i in range(2):
            if F <= 0:
                break
            bundles: List[Tuple[float, int, List[int], float]] = []
            max_b = min(F, max_bundle)
            for k in range(K):
                if skip_k[k]:
                    continue
                n_idx = next_idxs[k]
                if n_idx >= num_bt:
                    skip_k[k] = True
                    continue
                tc_k = bt_tup[n_idx]
                dq_k = dq_vec[k]
                if dq_k <= 1e-9:
                    skip_k[k] = True
                    continue
                tc_se_req = tc_k * inv_bw_needed - 1e-9
                if cqi_sums[k] + row_max_free[k] * max_b < tc_se_req:
                    skip_k[k] = True
                    continue
                row_k = r_cqi_list[k]
                cands_k = cand_lists[k]
                if cands_k is None:
                    cands_k = sorted(free_rbs, key=row_k.__getitem__, reverse=True)
                    cand_lists[k] = cands_k
                se_acc = cqi_sums[k]
                cnt = rb_counts[k]
                b_rbs: List[int] = []
                found = False
                for n_r in cands_k:
                    if pass_i > 0 and not free_bool[n_r]:
                        continue
                    se_acc += row_k[n_r]
                    cnt += 1
                    b_rbs.append(n_r)
                    if se_acc >= tc_se_req:
                        avg_se = se_acc / cnt
                        b_m = int(avg_se * 32.0)
                        if b_m >= 199:
                            m_idx = 27
                        else:
                            m_idx = mcs_bins[b_m]
                            while m_idx < 27 and mcs_se_tup[m_idx + 1] <= avg_se + 1e-9:
                                m_idx += 1
                        if m_idx >= 0 and mcs_se_tup[m_idx] * cnt >= tc_se_req:
                            if R_v[k] <= 0.0:
                                mult = 2.5 if content_marginal_c3 else starved_bonus
                            elif content_marginal_c3 and q_curr[k] < min_quality_threshold:
                                mult = 1.0 + 0.8 * (min_quality_threshold - q_curr[k]) / max(min_quality_threshold, 1e-6)
                            else:
                                mult = 1.0
                            bundles.append(((dq_k / len(b_rbs)) * mult, k, b_rbs, se_acc))
                            found = True
                            break
                    if len(b_rbs) >= max_b:
                        break
                if not found:
                    skip_k[k] = True
            if not bundles:
                break
            bundles.sort(reverse=True)
            accepted_any = False
            for _, k_cand, b_rbs, se_acc in bundles:
                if F <= 0:
                    break
                ok = True
                for n_r in b_rbs:
                    if not free_bool[n_r]:
                        ok = False
                        break
                if not ok:
                    continue
                accepted_any = True
                for n_r in b_rbs:
                    free_bool[n_r] = False
                alloc_lists[k_cand].extend(b_rbs)
                b_len = len(b_rbs)
                rb_counts[k_cand] += b_len
                cqi_sums[k_cand] = se_acc
                R_mcs[k_cand], R_v[k_cand] = _fast_rate(se_acc, rb_counts[k_cand])
                q_curr[k_cand] = _uav_q(k_cand, R_v[k_cand])
                rv_c = R_v[k_cand]
                if is_unif:
                    n_next = int((rv_c + 1e-9) * inv_step)
                    if n_next > num_bt:
                        n_next = num_bt
                    elif n_next > 0 and bt_tup[n_next - 1] > rv_c + 1e-9:
                        n_next -= 1
                    while n_next < num_bt and bt_tup[n_next] <= rv_c + 1e-9:
                        n_next += 1
                else:
                    n_next = bisect_right(bt_tup, rv_c + 1e-9)
                next_idxs[k_cand] = n_next
                dq_vec[k_cand] = (_uav_q(k_cand, bt_tup[n_next]) - q_curr[k_cand]) if n_next < num_bt else 0.0
                F -= b_len
            if not accepted_any:
                break

        if F > 0:
            # Remaining RBs cannot lift any UAV another tier -> assign to highest weighted SE
            rem_rbs = [n_r for n_r in free_rbs if free_bool[n_r]]
            rem_arr = np.asarray(rem_rbs, dtype=int)
            rem_winners = np.argmax(weights_k[:, None] * r_cqi_eff[:, rem_arr], axis=0).tolist()
            touched: List[int] = []
            for n_r, best_k in zip(rem_rbs, rem_winners):
                alloc_lists[best_k].append(n_r)
                rb_counts[best_k] += 1
                cqi_sums[best_k] += r_cqi_list[best_k][n_r]
                touched.append(best_k)
            for k in set(touched):
                R_mcs[k], R_v[k] = _fast_rate(cqi_sums[k], rb_counts[k])
                if q_curr is not None:
                    q_curr[k] = _uav_q(k, R_v[k])

    # --------------------------------------------------------------------------
    # STAGE 3: Monotonic Donor-to-Shortfall Swap (Lifting Zero-Bitrate Edge UAVs)
    # --------------------------------------------------------------------------
    zero_uavs = [k for k in range(K) if R_v[k] <= 0.0]
    if zero_uavs:
        # Sort zero-bitrate UAVs by highest mean CQI first (fewest RBs needed)
        mean_se_flat = mean_se_1d.tolist()
        zero_uavs.sort(key=mean_se_flat.__getitem__, reverse=True)
        c1 = bt_tup[0]
        if q_curr is None:
            q_curr = [_uav_q(k, R_v[k]) for k in range(K)]
        donors = sorted(
            [d for d in range(K) if rb_counts[d] >= 2 and R_v[d] > c1],
            key=q_curr.__getitem__,
            reverse=True,
        )
        for k_starve in zero_uavs[:swap_starved]:
            donors = [d for d in donors if rb_counts[d] >= 2 and R_v[d] > c1]
            if not donors:
                break
            best_swap = None
            best_net_dq = 0.0
            row_s = r_cqi_list[k_starve]
            for d in donors[:swap_donors]:
                row_d = r_cqi_list[d]
                alloc_d = alloc_lists[d]
                min1_n = alloc_d[0]
                min1_v = row_d[min1_n]
                if len(alloc_d) > 2:
                    min2_n = alloc_d[1]
                    min2_v = row_d[min2_n]
                    if min2_v < min1_v:
                        min1_n, min2_n = min2_n, min1_n
                        min1_v, min2_v = min2_v, min1_v
                    for n_cand in alloc_d[2:]:
                        v_cand = row_d[n_cand]
                        if v_cand < min1_v:
                            min2_n, min2_v = min1_n, min1_v
                            min1_n, min1_v = n_cand, v_cand
                        elif v_cand < min2_v:
                            min2_n, min2_v = n_cand, v_cand
                    d_cands = (min1_n, min2_n)
                else:
                    d_cands = (min1_n,) if row_d[alloc_d[0]] <= row_d[alloc_d[1]] else (alloc_d[1],)
                d_cnt = rb_counts[d]
                d_sum = cqi_sums[d]
                s_cnt = rb_counts[k_starve]
                s_sum = cqi_sums[k_starve]
                q_d_old = q_curr[d]
                moved: List[int] = []
                for n_mv in d_cands:
                    moved.append(n_mv)
                    d_cnt -= 1
                    d_sum -= row_d[n_mv]
                    s_cnt += 1
                    s_sum += row_s[n_mv]
                    if s_sum * rb_bandwidth_mhz >= c1 - 1e-9:
                        _, new_rv_s = _fast_rate(s_sum, s_cnt)
                        if new_rv_s >= c1 - 1e-9:
                            if d_sum * rb_bandwidth_mhz >= c1 - 1e-9:
                                _, new_rv_d = _fast_rate(d_sum, d_cnt)
                                if new_rv_d >= c1 - 1e-9:
                                    net_dq = _uav_q(k_starve, new_rv_s) + (_uav_q(d, new_rv_d) - q_d_old)
                                    if net_dq > best_net_dq + 1e-6:
                                        best_net_dq = net_dq
                                        best_swap = (d, list(moved))
                            break
            if best_swap is not None:
                d_win, mv_list = best_swap
                mv_set = set(mv_list)
                alloc_lists[d_win] = [n_idx for n_idx in alloc_lists[d_win] if n_idx not in mv_set]
                alloc_lists[k_starve].extend(mv_list)
                row_dw = r_cqi_list[d_win]
                for n_mv in mv_list:
                    rb_counts[d_win] -= 1
                    rb_counts[k_starve] += 1
                    cqi_sums[d_win] -= row_dw[n_mv]
                    cqi_sums[k_starve] += row_s[n_mv]
                R_mcs[d_win], R_v[d_win] = _fast_rate(cqi_sums[d_win], rb_counts[d_win])
                R_mcs[k_starve], R_v[k_starve] = _fast_rate(cqi_sums[k_starve], rb_counts[k_starve])
                q_curr[d_win] = _uav_q(d_win, R_v[d_win])
                q_curr[k_starve] = _uav_q(k_starve, R_v[k_starve])

    # --------------------------------------------------------------------------
    # STAGE 4: Single-RB local polish (accept only strictly positive net quality gain)
    # --------------------------------------------------------------------------
    if polish_iters > 0 and K > 1:
        if q_curr is None:
            q_curr = [_uav_q(k, R_v[k]) for k in range(K)]
        for _ in range(polish_iters):
            best = None
            best_gain = 1e-6
            order_r = sorted(range(K), key=lambda k: q_curr[k])[:3]
            for r in order_r:
                row_r = r_cqi_list[r]
                for d in range(K):
                    if d == r or rb_counts[d] < 2:
                        continue
                    row_d = r_cqi_list[d]
                    q_d_old = q_curr[d]
                    q_r_old = q_curr[r]
                    cands = sorted(alloc_lists[d], key=row_d.__getitem__)[:2]
                    for n_mv in cands:
                        d_sum = cqi_sums[d] - row_d[n_mv]
                        r_sum = cqi_sums[r] + row_r[n_mv]
                        _, rv_d = _fast_rate(d_sum, rb_counts[d] - 1)
                        _, rv_r = _fast_rate(r_sum, rb_counts[r] + 1)
                        gain = (_uav_q(d, rv_d) - q_d_old) + (_uav_q(r, rv_r) - q_r_old)
                        if gain > best_gain:
                            best_gain = gain
                            best = (r, d, n_mv)
            if best is None:
                break
            r, d, n_mv = best
            alloc_lists[d].remove(n_mv)
            alloc_lists[r].append(n_mv)
            rb_counts[d] -= 1
            rb_counts[r] += 1
            cqi_sums[d] -= r_cqi_list[d][n_mv]
            cqi_sums[r] += r_cqi_list[r][n_mv]
            R_mcs[d], R_v[d] = _fast_rate(cqi_sums[d], rb_counts[d])
            R_mcs[r], R_v[r] = _fast_rate(cqi_sums[r], rb_counts[r])
            q_curr[d] = _uav_q(d, R_v[d])
            q_curr[r] = _uav_q(r, R_v[r])

    # Monotonicity guard: never return worse planned quality than plain greedy
    if sum(_uav_q(k, R_v[k]) for k in range(K)) < sum(_uav_q(k, rv_greedy[k]) for k in range(K)) - 1e-9:
        x_tk = np.zeros((K, N), dtype=int)
        x_tk[winners, n_idx_arr] = 1
        r_cqi_true = CQI_SE_TABLE[cqi_true_t] if cqi_true_t is not None else None
        R_cqi, R_mcs_g, R_v_g, bler_g = compute_mcs_and_video_rate(
            x_tk, r_cqi_plan, bitrates_avail, rb_bandwidth_mhz,
            r_cqi_true=r_cqi_true, bler_steepness=bler_steepness,
            uplink_power_cap=uplink_power_cap, power_ref_rbs=power_ref_rbs,
            eesm_mcs=eesm_mcs, eesm_beta=eesm_beta, olla_offsets=olla_offsets,
        )
        return x_tk, R_cqi, R_mcs_g, R_v_g, bler_g

    # Reconstruct binary OFDMA allocation matrix once & evaluate true BLER
    x_tk = np.zeros((K, N), dtype=int)
    owner = [0] * N
    for k in range(K):
        ak = alloc_lists[k]
        if ak:
            for n_r in ak:
                owner[n_r] = k
    x_tk[owner, n_idx_arr] = 1

    R_cqi_arr = np.asarray(cqi_sums, dtype=float) * rb_bandwidth_mhz
    R_mcs_arr = np.asarray(R_mcs, dtype=float)
    R_v_nom = np.asarray(R_v, dtype=float)
    if eesm_mcs or olla_offsets is not None or cqi_true_t is not None:
        r_cqi_true = CQI_SE_TABLE[cqi_true_t] if cqi_true_t is not None else None
        return (
            x_tk,
            *compute_mcs_and_video_rate(
                x_tk,
                r_cqi_plan,
                bitrates_avail,
                rb_bandwidth_mhz,
                r_cqi_true=r_cqi_true,
                bler_steepness=bler_steepness,
                uplink_power_cap=uplink_power_cap,
                power_ref_rbs=power_ref_rbs,
                eesm_mcs=eesm_mcs,
                eesm_beta=eesm_beta,
                olla_offsets=olla_offsets,
            ),
        )
    return x_tk, R_cqi_arr, R_mcs_arr, R_v_nom, np.zeros(K, dtype=float)


def inner_layer_dp_mckp(
    cqi_obs_t: np.ndarray,
    theta_k: np.ndarray,
    beta_k: np.ndarray,
    R_v_hist: np.ndarray,
    t: int,
    bitrates_avail: np.ndarray,
    rb_bandwidth_mhz: float = 0.180,
    window_size: int = 10,
) -> Tuple[float, np.ndarray]:
    """DP multiple-choice knapsack UPPER BOUND on the one-step quality sum (small K, N).

    Each UAV k choosing m in 0..N RBs gets the sum of its m best RBs, ignoring that an RB can serve
    only one UAV (relaxed exclusivity), and it ignores link errors. It is therefore an upper bound,
    valid as a reference only on the error-free paper channel, not an achievable optimum.
    Returns (upper_bound_Q_sum, rb_counts_per_uav).
    """
    K, N = cqi_obs_t.shape
    r_obs = CQI_SE_TABLE[cqi_obs_t]
    bt_tup = tuple(float(v) for v in bitrates_avail)

    start_idx = max(0, t - window_size + 1)
    prev_sum = np.sum(R_v_hist[start_idx:t], axis=0) if t > 0 else np.zeros(K, dtype=float)
    win_len = float(min(t + 1, window_size))

    # Value table val[k, m] = Q_{t,k} when UAV k gets m RBs
    val = np.zeros((K, N + 1), dtype=float)
    for k in range(K):
        sorted_se = np.sort(r_obs[k])[::-1]
        prefix_se = np.concatenate(([0.0], np.cumsum(sorted_se)))
        for m in range(N + 1):
            _, rv = single_uav_rate(float(prefix_se[m]), m, bt_tup, rb_bandwidth_mhz)
            r_bar = (float(prev_sum[k]) + rv) / win_len
            if r_bar > 1e-9:
                val[k, m] = max(float(theta_k[k]) * math.log10(float(beta_k[k]) * r_bar), 0.0)

    dp = np.full((K + 1, N + 1), -1e18, dtype=float)
    choice = np.zeros((K + 1, N + 1), dtype=int)
    dp[0, 0] = 0.0
    for k in range(K):
        for cap in range(N + 1):
            best_v = -1e18
            best_m = 0
            for m in range(cap + 1):
                cand = dp[k, cap - m] + val[k, m]
                if cand > best_v:
                    best_v = cand
                    best_m = m
            dp[k + 1, cap] = best_v
            choice[k + 1, cap] = best_m

    counts = np.zeros(K, dtype=int)
    rem = N
    for k in range(K, 0, -1):
        m = int(choice[k, rem])
        counts[k - 1] = m
        rem -= m
    return float(dp[K, N]), counts


def inner_layer_lagrangian_bound(
    cqi_obs_t: np.ndarray,
    theta_k: np.ndarray,
    beta_k: np.ndarray,
    R_v_hist: np.ndarray,
    t: int,
    rb_bandwidth_mhz: float = 0.180,
    window_size: int = 10,
) -> float:
    """Lagrangian / water-filling upper bound on instantaneous Q_t (continuous rate relaxation)."""
    K, N = cqi_obs_t.shape
    r_max_k = np.max(CQI_SE_TABLE[cqi_obs_t], axis=1) * rb_bandwidth_mhz
    start_idx = max(0, t - window_size + 1)
    prev_sum = np.sum(R_v_hist[start_idx:t], axis=0) if t > 0 else np.zeros(K, dtype=float)
    win_len = float(min(t + 1, window_size))

    # Bisection on dual multiplier mu >= 0 for sum_k m_k <= N
    lo, hi = 1e-6, 100.0
    ln10 = math.log(10.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        # Optimal continuous m_k >= 0 maximizing theta_k * log10(beta_k * (prev_sum_k + m_k * r_max_k)/W) - mid * m_k
        m_k = np.maximum(theta_k / (mid * ln10) - prev_sum / np.maximum(r_max_k, 1e-6), 0.0)
        if float(np.sum(m_k)) > N:
            lo = mid
        else:
            hi = mid
    m_opt = np.maximum(theta_k / (hi * ln10) - prev_sum / np.maximum(r_max_k, 1e-6), 0.0)
    r_bar = (prev_sum + m_opt * r_max_k) / win_len
    q_k = np.where(r_bar > 1e-9, np.maximum(theta_k * np.log10(beta_k * np.maximum(r_bar, 1e-9)), 0.0), 0.0)
    return float(np.sum(q_k))


# ==============================================================================
# STEP 5: C2 LIGHTWEIGHT LSTM CHANNEL PREDICTOR
