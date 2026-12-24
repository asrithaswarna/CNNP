"""Scheduler Evaluation Loop across Classical & DRL Algorithms."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from uav_opt.agents.dqn import BasePaperDQNAgent
from uav_opt.agents.ppo import AttentionPPOAgent, RichStateTracker, learned_priority_weights, lyapunov_priority_weights, visible_profiles
from uav_opt.agents.predictor import (
    calibrate_episode_forecasts,
    effective_cqi_forecast,
    predict_cqi_with_uncertainty,
)
from uav_opt.channel_a2g import ChannelEpisode
from uav_opt.config import SimConfig
from uav_opt.inner_base import inner_layer_base
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import HARQTracker, OLLAController, compute_mcs_and_video_rate
from uav_opt.metrics import jain_fairness_index
from uav_opt.tables import CQI_SE_TABLE
from uav_opt.video import compute_video_quality


def segment_switch_rate(
    rv_nom_hist: np.ndarray, bitrates: np.ndarray, seg_ttis: int = 50, tti_ms: float = 1.0, warmup: int = 0
) -> float:
    """Encoder bitrate switches per UAV per second at a realistic time scale.

    The per-TTI nominal rate fluctuates with the channel, but a video encoder changes bitrate per
    segment. Here each UAV's segment bitrate is the ladder rate at or below the segment-mean nominal
    rate, and a switch is counted when it changes between consecutive segments (default 50 ms).
    """
    x = rv_nom_hist[warmup:]
    n_seg = x.shape[0] // seg_ttis
    if n_seg < 2:
        return 0.0
    seg_mean = x[: n_seg * seg_ttis].reshape(n_seg, seg_ttis, -1).mean(axis=1)
    ladder = np.concatenate(([0.0], np.sort(np.asarray(bitrates, dtype=float))))
    idx = np.searchsorted(ladder, seg_mean + 1e-9, side="right") - 1
    changes = np.sum(idx[1:] != idx[:-1])
    dur_s = (n_seg - 1) * seg_ttis * tti_ms * 1e-3
    return float(changes) / (x.shape[1] * dur_s)


def evaluate_scheduler(
    ep: ChannelEpisode,
    mode: str,
    cfg: SimConfig,
    *,
    dqn_agent: Optional[BasePaperDQNAgent] = None,
    dqn_c3_agent: Optional[BasePaperDQNAgent] = None,
    ppo_agent: Optional[Any] = None,
    predictor: Optional[Any] = None,
    bitrates: Optional[np.ndarray] = None,
    fixed_alpha: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate one scheduling algorithm on an identical ChannelEpisode."""
    T, K, N = ep.cqi_obs.shape
    bt_grid = cfg.discrete_bitrates() if bitrates is None else bitrates

    R_v_hist = np.zeros((T, K), dtype=float)
    R_mcs_hist = np.zeros((T, K), dtype=float)
    Q_t_hist = np.zeros(T, dtype=float)
    Q_tk_hist = np.zeros((T, K), dtype=float)
    bw_uav_hist = np.zeros((T, K), dtype=float)
    waste_hist = np.zeros(T, dtype=float)
    waste_sel_hist = np.zeros(T, dtype=float)
    bler_hist = np.zeros((T, K), dtype=float)
    x_history = np.zeros((T, K, N), dtype=int)
    alpha_hist = np.zeros((T, K), dtype=float)
    aoi_hist = np.zeros((T, K), dtype=float)
    per_tti_ms = np.zeros(T, dtype=float)
    outer_ms_arr = np.zeros(T, dtype=float)
    inner_ms_arr = np.zeros(T, dtype=float)

    use_pred_mode = mode in ("Proposed (C1-C5)", "Lyapunov-MU + C2-ACI + C3")
    conformal_cov_pct = float("nan")
    trust_score_mean = 1.0
    if predictor is not None and cfg.use_predictor and use_pred_mode:
        _pred_h, _pred_u = predict_cqi_with_uncertainty(predictor, ep, cfg.lstm_history)
        pred_cqi, pred_std = effective_cqi_forecast(_pred_h, _pred_u, cfg.predictor_multistep_blend)
        if cfg.conformal_enabled:
            pred_std, trust_hist, conformal_cov_pct, trust_score_mean = calibrate_episode_forecasts(
                pred_cqi, pred_std, ep, cfg
            )
    else:
        pred_cqi = np.mean(ep.cqi_obs, axis=2)
        pred_std = None
    obs_mean_all = np.mean(ep.cqi_obs, axis=2) / 15.0
    obs_mean_raw_all = obs_mean_all * 15.0
    if ppo_agent is not None and hasattr(ppo_agent, "net") and ppo_agent.net.training:
        ppo_agent.net.eval()

    last_rb_share = np.full(K, 1.0 / K, dtype=float)
    dqn_alpha_prev = 1.0
    dqn_reward_prev = 0.0
    R_v_ref_hist = np.zeros((T, K), dtype=float)
    win_ref_sum = np.zeros(K, dtype=float)
    t_sched_total = 0.0
    win_prev_sum = np.zeros(K, dtype=float)
    W = cfg.window_size_t0
    z_out = np.zeros(K, dtype=float)
    aoi_vec = np.zeros(K, dtype=float)
    hyst_up_cnt = np.zeros(K, dtype=int)
    outer_L = max(1, int(cfg.outer_interval))
    cached_alphas = np.ones(K, dtype=float)
    cached_prio = np.ones(K, dtype=float)

    use_true_cqi = ep.cqi_true if cfg.scenario == "a2g" else None
    use_cap = bool(cfg.scenario == "a2g" and cfg.uplink_power_cap)
    use_eesm = bool(cfg.scenario == "a2g" and cfg.eesm_mcs)
    olla = (
        OLLAController(K, target_bler=cfg.olla_target_bler, step_up=cfg.olla_step_up)
        if (cfg.scenario == "a2g" and cfg.olla_enabled)
        else None
    )
    olla_rng = np.random.default_rng(cfg.master_seed + 99)
    prev_rv_nom = np.zeros(K, dtype=float)
    rv_nom_hist = np.zeros((T, K), dtype=float)
    harq = (
        HARQTracker(
            num_uavs=K,
            max_retx=cfg.harq_max_retx,
            rtt_ttis=cfg.harq_rtt_ttis,
            chase_gain=cfg.harq_chase_gain,
            tti_ms=cfg.tti_duration_ms,
            seed=cfg.master_seed,
        )
        if (cfg.scenario == "a2g" and cfg.harq_enabled)
        else None
    )

    rich = RichStateTracker(cfg, K, N, bt_grid) if (cfg.ppo_rich_state and ppo_agent is not None) else None

    for t in range(T):
        # C4: decisions use the scheduler-visible profile, quality is always scored with the TRUE profile.
        th_v, bt_v = visible_profiles(ep, t, cfg)
        th_true, bt_true = ep.true_at(t)
        sum_prev_full = win_prev_sum + R_v_hist[t - W] if t >= W else win_prev_sum
        win_cnt = min(t, W)
        r_bar_prev = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(sum_prev_full * (1.0 / win_cnt), cfg.rbar_floor)

        t0 = time.perf_counter()
        t_inner_start = t0

        olla_off = olla.offsets if olla is not None else None

        # HARQ retransmissions due now occupy RBs, so new transmissions see a narrower band (all schedulers alike).
        n_ret = min(harq.due_rbs(t), N - 1) if (harq is not None and cfg.harq_uses_rbs) else 0
        N_eff = N - n_ret
        cqi_obs_t = ep.cqi_obs[t][:, n_ret:]
        cqi_true_use = ep.cqi_true[t][:, n_ret:] if use_true_cqi is not None else None

        if mode == "Best-CQI":
            weights = np.ones(K, dtype=float)
            x_tk, _, R_mcs, R_v, bler = inner_layer_base(
                cqi_obs_t, weights, bt_grid, cfg.rb_bandwidth_mhz,
                cqi_true_t=cqi_true_use,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
            )
            alpha_hist[t] = 0.0

        elif mode in ("Proportional Fair (PF)", "PF", "Best Fixed Alpha"):
            a_use = 1.0 if mode != "Best Fixed Alpha" else fixed_alpha
            weights = r_bar_prev ** (-a_use)
            x_tk, _, R_mcs, R_v, bler = inner_layer_base(
                cqi_obs_t, weights, bt_grid, cfg.rb_bandwidth_mhz,
                cqi_true_t=cqi_true_use,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
            )
            alpha_hist[t] = a_use

        elif mode in ("Round Robin (RR)", "RR"):
            x_tk = np.zeros((K, N_eff), dtype=int)
            for n in range(N_eff):
                x_tk[(t * N + n) % K, n] = 1
            r_obs = CQI_SE_TABLE[cqi_obs_t]
            r_true = CQI_SE_TABLE[cqi_true_use] if cqi_true_use is not None else None
            _, R_mcs, R_v, bler = compute_mcs_and_video_rate(
                x_tk, r_obs, bt_grid, cfg.rb_bandwidth_mhz,
                r_cqi_true=r_true, bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap, power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm, eesm_beta=cfg.eesm_beta, olla_offsets=olla_off,
            )
            alpha_hist[t] = -1.0

        elif mode == "Base Paper (DQN)":
            if dqn_agent is None:
                raise ValueError("dqn_agent must be provided for 'Base Paper (DQN)'.")
            prev_mcs_vec = R_mcs_hist[t - 1] if t > 0 else np.zeros(K, dtype=float)
            s_dqn = dqn_agent.build_state(dqn_reward_prev, prev_mcs_vec, dqn_alpha_prev)
            a_idx = dqn_agent.select_action(s_dqn, training=False)
            alpha_t = float(dqn_agent.alpha_grid[a_idx])
            dqn_alpha_prev = alpha_t
            alpha_hist[t] = alpha_t
            weights = r_bar_prev ** (-alpha_t)
            x_tk, _, R_mcs, R_v, bler = inner_layer_base(
                cqi_obs_t, weights, bt_grid, cfg.rb_bandwidth_mhz,
                cqi_true_t=cqi_true_use,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
            )
            # Track shadow PF (alpha0 = 1) reward R_t = Q_t - Q_t^o for exact Eq. (22) state
            r_bar_ref = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(
                (win_ref_sum + R_v_ref_hist[t - W] if t >= W else win_ref_sum) * (1.0 / win_cnt),
                cfg.rbar_floor,
            )
            _, _, _, R_v_ref, _ = inner_layer_base(
                cqi_obs_t, r_bar_ref ** (-1.0), bt_grid, cfg.rb_bandwidth_mhz,
                cqi_true_t=cqi_true_use,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
            )
            R_v_ref_hist[t] = R_v_ref
            win_ref_sum = win_ref_sum + R_v_ref - (R_v_ref_hist[t - (W - 1)] if W > 1 and t >= W - 1 else 0.0)
            R_v_hist[t] = R_v
            _, Q_curr_tmp, _ = compute_video_quality(R_v_hist, t, W, th_true, bt_true)
            _, Q_ref_tmp, _ = compute_video_quality(R_v_ref_hist, t, W, th_true, bt_true)
            dqn_reward_prev = float(Q_curr_tmp - Q_ref_tmp)

        elif mode in ("Ablation: DQN + C3 Repair", "DQN (C3-trained) + C3 Repair"):
            c3_trained = mode.startswith("DQN (C3-trained)")
            dqn_agent_use = dqn_c3_agent if c3_trained else dqn_agent
            if dqn_agent_use is None:
                raise ValueError("dqn_agent (or dqn_c3_agent for the C3-trained mode) must be provided.")
            prev_mcs_vec = R_mcs_hist[t - 1] if t > 0 else np.zeros(K, dtype=float)
            s_dqn = dqn_agent_use.build_state(dqn_reward_prev, prev_mcs_vec, dqn_alpha_prev)
            a_idx = dqn_agent_use.select_action(s_dqn, training=False)
            alpha_t = float(dqn_agent_use.alpha_grid[a_idx])
            dqn_alpha_prev = alpha_t
            alpha_hist[t] = alpha_t
            weights = (r_bar_prev ** (-alpha_t)) * ((th_v / cfg.theta_base) ** cfg.content_weight_power)
            x_tk, _, R_mcs, R_v, bler = inner_layer_bitrate_aware(
                cqi_obs_t, weights, ep.distances_2d[t], th_v, bt_v,
                R_v_hist, t, bt_grid, rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0, var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost, pred_cqi_mean=None,
                cqi_true_t=cqi_true_use,
                enable_repair=True, prev_sum_k=win_prev_sum,
                seed_rr_frac=cfg.rr_seed_frac, rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
            )
            dqn_reward_prev = float(Q_t_hist[t - 1]) if t > 0 else 0.0

        elif mode in (
            "PF + C3 Repair", "RR + C3 Repair", "PF + Filter (No Repair)", "RR + Filter (No Repair)",
        ):
            # Same inner layer as DQN+C3 with a fixed non-learning allocation rule (fair baseline).
            # "+ Filter (No Repair)" keeps the variance filter and distance boost but disables the repair
            # stages, so (C3 Repair) - (Filter, No Repair) isolates the gain of the repair step itself.
            is_rr = mode.startswith("RR")
            repair_on = mode.endswith("C3 Repair")
            weights = np.ones(K, dtype=float) if is_rr else (r_bar_prev ** (-1.0)) * ((th_v / cfg.theta_base) ** cfg.content_weight_power)
            rr_owner = (t * N + np.arange(N_eff)) % K if is_rr else None
            alpha_hist[t] = -1.0 if is_rr else 1.0
            x_tk, _, R_mcs, R_v, bler = inner_layer_bitrate_aware(
                cqi_obs_t, weights, ep.distances_2d[t], th_v, bt_v,
                R_v_hist, t, bt_grid, rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0, var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost, pred_cqi_mean=None,
                cqi_true_t=cqi_true_use,
                enable_repair=repair_on, prev_sum_k=win_prev_sum,
                rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
                init_owner=rr_owner,
                content_marginal_c3=cfg.content_marginal_c3,
                min_quality_threshold=cfg.min_quality_threshold,
            )

        elif mode == "Lyapunov-MU + C2-ACI + C3":
            use_pred = predictor is not None and cfg.use_predictor
            pred_in = pred_cqi[t] if use_pred else None
            pred_std_in = pred_std[t] if (use_pred and pred_std is not None) else None
            weights = lyapunov_priority_weights(r_bar_prev, th_v, z_out, aoi_vec, cfg, use_content=cfg.content_aware)
            alpha_hist[t] = 1.0
            t_inner_start = time.perf_counter()
            x_tk, _, R_mcs, R_v, bler = inner_layer_bitrate_aware(
                cqi_obs_t,
                weights,
                ep.distances_2d[t],
                th_v,
                bt_v,
                R_v_hist,
                t,
                bt_grid,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0,
                var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_in if (use_pred and cfg.predictor_in_weights) else None,
                pred_cqi_std=pred_std_in if (use_pred and cfg.predictor_in_weights) else None,
                pred_uncertainty_k=cfg.predictor_uncertainty_k,
                pred_up_gain=cfg.predictor_up_gain,
                pred_down_gain=cfg.predictor_down_gain,
                content_marginal_c3=cfg.content_marginal_c3,
                min_quality_threshold=cfg.min_quality_threshold,
                cqi_true_t=cqi_true_use,
                enable_repair=cfg.enable_repair,
                seed_rr_frac=cfg.rr_seed_frac, rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
                obs_mean_cqi=obs_mean_raw_all[t],
                prev_sum_k=win_prev_sum,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
            )

        elif mode in (
            "Proposed (C1-C5)",
            "Ablation: PPO + C3 (No LSTM)",
        ):
            if ppo_agent is None:
                raise ValueError(f"ppo_agent must be provided for '{mode}'.")
            use_pred = mode == "Proposed (C1-C5)" and cfg.use_predictor
            obs_mean_raw = obs_mean_raw_all[t]
            pred_in = pred_cqi[t] if use_pred else obs_mean_raw
            pred_std_in = pred_std[t] if (use_pred and pred_std is not None) else None
            # Two-timescale O-RAN Near-RT/dApp split: query neural policy every outer_interval TTIs
            if t % outer_L == 0:
                state_t = AttentionPPOAgent.build_uav_state(
                    ep, t, pred_in, r_bar_prev, last_rb_share, N,
                    obs_mean_t=obs_mean_all[t], obs_mean_prev=obs_mean_all[t - 1] if t > 0 else None,
                    theta_vis=th_v, beta_vis=bt_v,
                    extra=rich.features(th_v, r_bar_prev) if rich is not None else None,
                )
                if hasattr(ppo_agent, "act_with_priority"):
                    cached_alphas, cached_prio, _, _, _ = ppo_agent.act_with_priority(state_t, deterministic=True)
                else:
                    cached_alphas, _, _, _ = ppo_agent.act(state_t, deterministic=True)
                    cached_prio = np.ones_like(cached_alphas)
            alphas, prio_mult = cached_alphas, cached_prio
            alpha_hist[t] = alphas
            weights = learned_priority_weights(r_bar_prev, alphas, prio_mult, th_v, bt_v, cfg)
            t_inner_start = time.perf_counter()
            x_tk, _, R_mcs, R_v, bler = inner_layer_bitrate_aware(
                cqi_obs_t,
                weights,
                ep.distances_2d[t],
                th_v,
                bt_v,
                R_v_hist,
                t,
                bt_grid,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0,
                var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_in if (use_pred and cfg.predictor_in_weights) else None,
                pred_cqi_std=pred_std_in if (use_pred and cfg.predictor_in_weights) else None,
                pred_uncertainty_k=cfg.predictor_uncertainty_k,
                pred_up_gain=cfg.predictor_up_gain,
                pred_down_gain=cfg.predictor_down_gain,
                content_marginal_c3=cfg.content_marginal_c3,
                min_quality_threshold=cfg.min_quality_threshold,
                cqi_true_t=cqi_true_use,
                enable_repair=cfg.enable_repair,
                seed_rr_frac=cfg.rr_seed_frac, rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
                obs_mean_cqi=obs_mean_raw,
                prev_sum_k=win_prev_sum,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=use_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=use_eesm,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_off,
                rbg_size=cfg.rbg_size,
            )
        else:
            raise ValueError(f"Unknown scheduler mode: {mode}")

        t_end = time.perf_counter()
        per_tti_ms[t] = (t_end - t0) * 1000.0
        outer_ms_arr[t] = max((t_inner_start - t0) * 1000.0, 0.0)
        inner_ms_arr[t] = (t_end - t_inner_start) * 1000.0
        t_sched_total += per_tti_ms[t]

        if n_ret > 0:
            x_full = np.zeros((K, N), dtype=int)
            x_full[:, n_ret:] = x_tk
            x_tk = x_full

        if olla is not None:
            olla.update(bler, np.sum(x_tk, axis=1) > 0, rng=olla_rng)

        r_v_nom = np.where(bler < 0.999999, R_v / np.maximum(1.0 - bler, 1e-6), 0.0)
        if cfg.hysteresis_up_ttis > 1 and t > 0:
            want_up = (r_v_nom > prev_rv_nom + 1e-9) & (prev_rv_nom > 0.0)
            hyst_up_cnt = np.where(want_up, hyst_up_cnt + 1, 0)
            block_up = want_up & (hyst_up_cnt < cfg.hysteresis_up_ttis)
            r_v_nom = np.where(block_up, prev_rv_nom, r_v_nom)
            R_v = r_v_nom * (1.0 - bler)
            hyst_up_cnt = np.where(r_v_nom > prev_rv_nom + 1e-9, 0, hyst_up_cnt)
        elif cfg.bitrate_hysteresis_mbps > 0.0 and t > 0:
            keep = (
                (prev_rv_nom > 0.0)
                & (prev_rv_nom <= R_mcs + 1e-9)
                & (np.abs(r_v_nom - prev_rv_nom) < cfg.bitrate_hysteresis_mbps)
            )
            r_v_nom = np.where(keep, prev_rv_nom, r_v_nom)
            R_v = r_v_nom * (1.0 - bler)
        prev_rv_nom = r_v_nom
        rv_nom_hist[t] = r_v_nom

        if harq is not None:
            R_v = harq.step(t, r_v_nom, bler, rbs=np.sum(x_tk, axis=1))

        x_history[t] = x_tk
        last_rb_share = np.sum(x_tk, axis=1) / float(N)
        R_v_hist[t] = R_v
        win_prev_sum = win_prev_sum + R_v
        if W > 1 and t >= W - 1:
            win_prev_sum = win_prev_sum - R_v_hist[t - (W - 1)]
        R_mcs_hist[t] = R_mcs
        bler_hist[t] = bler
        Q_tk, Q_t, _ = compute_video_quality(R_v_hist, t, cfg.window_size_t0, th_true, bt_true)
        if rich is not None:
            rich.update(R_mcs, R_v, x_tk, Q_tk)
        z_out = np.maximum(z_out + (R_v <= 0.01).astype(float) - cfg.lyap_target_outage, 0.0)
        aoi_vec = np.where(R_v > 0.01, 0.0, aoi_vec + cfg.tti_duration_ms)
        aoi_hist[t] = aoi_vec
        Q_t_hist[t] = Q_t
        Q_tk_hist[t] = Q_tk
        bw_uav_hist[t] = np.sum(x_tk, axis=1) * cfg.rb_bandwidth_mhz
        waste_hist[t] = np.sum(np.maximum(R_mcs - R_v, 0.0))
        waste_sel_hist[t] = np.sum(np.maximum(R_mcs - r_v_nom, 0.0))

    w = min(cfg.warmup_ttis, max(0, T - 10))
    avg_q_per_uav = np.mean(Q_tk_hist[w:], axis=0)
    jfi = jain_fairness_index(avg_q_per_uav)
    p5_q = float(np.percentile(avg_q_per_uav, 5))
    outage_per_uav = np.mean(R_v_hist[w:] <= 0.01, axis=0)
    p95_lat_ms, mean_buf_pkts, harq_drop_rate = harq.summary() if harq is not None else (cfg.tti_duration_ms, 0.0, 0.0)
    dur_s = max((T - w - 1) * cfg.tti_duration_ms * 1e-3, 1e-6)
    switches_per_sec = float(np.sum(np.abs(np.diff(rv_nom_hist[w:], axis=0)) > 1e-6)) / (K * dur_s) if T - w > 1 else 0.0

    # C4 class-stratified QoE metrics (always scored against TRUE profiles)
    th_all_true, _ = ep.true_profiles()
    th_w = th_all_true[w:]
    q_w = Q_tk_hist[w:]
    out_w = (R_v_hist[w:] <= 0.01).astype(float)
    hi_mask = th_w > 1.05
    lo_mask = th_w < 0.90
    med_mask = (~hi_mask) & (~lo_mask)
    q_high = float(np.mean(q_w[hi_mask])) if np.any(hi_mask) else float(np.mean(q_w))
    q_med = float(np.mean(q_w[med_mask])) if np.any(med_mask) else float(np.mean(q_w))
    q_low = float(np.mean(q_w[lo_mask])) if np.any(lo_mask) else float(np.mean(q_w))
    outage_high_pct = float(np.mean(out_w[hi_mask]) * 100.0) if np.any(hi_mask) else float(np.mean(out_w) * 100.0)
    mw = np.where(hi_mask, cfg.mission_weight_high, np.where(lo_mask, cfg.mission_weight_low, cfg.mission_weight_med))
    weighted_qoe = float(np.mean(np.sum(mw * q_w, axis=1) / np.maximum(np.mean(mw, axis=1), 1e-9)))

    return {
        "mode": mode,
        "Q_t": Q_t_hist,
        "Q_tk": Q_tk_hist,
        "R_mcs_sum": np.sum(R_mcs_hist, axis=1),
        "R_v_sum": np.sum(R_v_hist, axis=1),
        "R_mcs_hist": R_mcs_hist,
        "R_v_hist": R_v_hist,
        "bw_uav": bw_uav_hist,
        "waste_mbps": waste_hist,
        "waste_selected_mbps": waste_sel_hist,
        "bler_hist": bler_hist,
        "x_hist": x_history,
        "alpha_hist": alpha_hist,
        "jains_fi": jfi,
        "p5_quality": p5_q,
        "outage_rate": outage_per_uav,
        "p95_latency_ms": p95_lat_ms,
        "mean_buffer_pkts": mean_buf_pkts,
        "harq_drop_rate": harq_drop_rate,
        "switches_per_sec": switches_per_sec,
        "switches_per_sec_seg": segment_switch_rate(rv_nom_hist, bt_grid, cfg.switch_segment_ttis, cfg.tti_duration_ms, w),
        "aoi_mean_ms": float(np.mean(aoi_hist[w:])),
        "aoi_p95_ms": float(np.percentile(aoi_hist[w:], 95)),
        "q_high": q_high,
        "q_med": q_med,
        "q_low": q_low,
        "outage_high_pct": outage_high_pct,
        "weighted_qoe": weighted_qoe,
        "conformal_coverage_pct": conformal_cov_pct,
        "trust_score_mean": trust_score_mean,
        "outer_ms_per_tti": float(np.mean(outer_ms_arr[w:])) if T > w else float(np.mean(outer_ms_arr)),
        "inner_ms_per_tti": float(np.mean(inner_ms_arr[w:])) if T > w else float(np.mean(inner_ms_arr)),
        "p99_ms_per_tti": float(np.percentile(per_tti_ms[w:], 99)) if T > w else float(np.percentile(per_tti_ms, 99)),
        "ms_per_tti": float(np.mean(per_tti_ms[w:])) if T > w else t_sched_total / max(T, 1),
    }
