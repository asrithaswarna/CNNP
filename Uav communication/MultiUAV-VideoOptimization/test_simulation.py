"""Unit and integration tests for MultiUAV-VideoOptimization."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

import main as entry_main
from uav_opt.agents import (
    AttentionPPOAgent,
    BasePaperDQNAgent,
    ChannelPredictorLSTM,
    train_base_dqn,
    train_cqi_predictor,
)
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.channel_paper import PaperChannelSimulator
from uav_opt.config import SimConfig, save_config_json, set_global_seed
from uav_opt.inner_base import inner_layer_base
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import compute_mcs_and_video_rate
from uav_opt.metrics import jain_fairness_index
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.tables import CQI_SE_TABLE, CQI_SINR_THRESHOLDS, MCS_SE_TABLE
from uav_opt.video import compute_video_quality


def test_tables_monotonic_and_bounds() -> None:
    assert len(CQI_SE_TABLE) == 16
    assert CQI_SE_TABLE[0] == 0.0
    assert np.all(np.diff(CQI_SE_TABLE) > 0)
    assert len(MCS_SE_TABLE) == 28
    assert np.all(np.diff(MCS_SE_TABLE) > 0)
    assert len(CQI_SINR_THRESHOLDS) == 14
    assert np.all(np.diff(CQI_SINR_THRESHOLDS) > 0)


def test_config_json_logging(tmp_path: Path) -> None:
    cfg = SimConfig(scenario="paper", master_seed=123, num_uavs=8, total_rbs=25)
    out = save_config_json(cfg, tmp_path / "run_001", extra={"phase": "0"})
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["config"]["scenario"] == "paper"
    assert data["config"]["master_seed"] == 123
    assert data["phase"] == "0"


def test_channel_bounds_and_reproducibility() -> None:
    cfg = SimConfig(num_uavs=8, total_rbs=25, eval_steps=30)
    for sim_cls in (PaperChannelSimulator, LAWNChannelSimulator):
        sim = sim_cls(cfg)
        ep1 = sim.generate(K=8, N=25, T=30, seed=77)
        ep2 = sim.generate(K=8, N=25, T=30, seed=77)
        assert ep1.cqi_true.shape == (30, 8, 25)
        assert np.array_equal(ep1.cqi_true, ep2.cqi_true)
        assert np.array_equal(ep1.cqi_obs, ep2.cqi_obs)
        assert np.all((ep1.cqi_true >= 1) & (ep1.cqi_true <= 15))
        assert np.all((ep1.cqi_obs >= 1) & (ep1.cqi_obs <= 15))


def test_ofdma_and_rate_ordering() -> None:
    rng = np.random.default_rng(42)
    K, N = 12, 52
    cqi = rng.integers(1, 16, size=(K, N))
    weights = rng.uniform(0.5, 2.0, size=K)
    bt = SimConfig().discrete_bitrates()

    x_base, R_cqi, R_mcs, R_v, bler = inner_layer_base(cqi, weights, bt)
    assert x_base.shape == (K, N)
    assert np.all(np.sum(x_base, axis=0) == 1)
    assert np.all(R_v <= R_mcs + 1e-9)
    assert np.all(R_mcs <= R_cqi + 1e-9)
    assert np.all(bler == 0.0)

    R_v_hist = np.zeros((15, K), dtype=float)
    dists = np.array([400.0, 800.0, 1200.0, 1600.0] * 3)
    theta_k = np.full(K, 0.976)
    beta_k = np.full(K, 143.2)
    x_c3, R_cqi_c3, R_mcs_c3, R_v_c3, _ = inner_layer_bitrate_aware(
        cqi, weights, dists, theta_k, beta_k, R_v_hist, 5, bt, enable_repair=True
    )
    assert np.all(np.sum(x_c3, axis=0) == 1)
    assert np.all(R_v_c3 <= R_mcs_c3 + 1e-9)
    assert np.all(R_mcs_c3 <= R_cqi_c3 + 1e-9)


def test_video_quality_and_jain_fairness() -> None:
    R_v_hist = np.ones((10, 4), dtype=float) * 2.0
    Q_tk, Q_sum, R_bar = compute_video_quality(R_v_hist, t=9, window_size=10)
    expected = 0.976 * np.log10(143.2 * 2.0)
    assert np.allclose(R_bar, 2.0)
    assert np.allclose(Q_tk, expected)
    assert pytest.approx(Q_sum, rel=1e-6) == 4.0 * expected
    assert pytest.approx(jain_fairness_index(Q_tk), rel=1e-6) == 1.0


def test_agents_smoke_step() -> None:
    from uav_opt.agents.predictor import ChannelPredictorGRU

    set_global_seed(42)
    cfg = SimConfig(
        num_uavs=8,
        total_rbs=25,
        eval_steps=25,
        dqn_episodes=2,
        dqn_episode_steps=20,
        lstm_epochs=2,
    )
    predictor, stats = train_cqi_predictor(cfg, seed=42)
    assert isinstance(predictor, (ChannelPredictorGRU, ChannelPredictorLSTM))
    assert "lstm_mae" in stats
    lstm_pred, _ = train_cqi_predictor(replace_cfg(cfg, predictor_type="lstm"), seed=42)
    assert isinstance(lstm_pred, ChannelPredictorLSTM)

    dqn_agent, dqn_hist = train_base_dqn(cfg, seed=42)
    assert isinstance(dqn_agent, BasePaperDQNAgent)
    assert len(dqn_hist) == 2

    ppo_agent = AttentionPPOAgent(cfg)
    ep = LAWNChannelSimulator(cfg).generate(K=8, N=25, T=25, seed=42)
    res_pf = evaluate_scheduler(ep, "PF", cfg)
    res_dqn = evaluate_scheduler(ep, "Base Paper (DQN)", cfg, dqn_agent=dqn_agent)
    assert res_pf["Q_t"].shape == (25,)
    assert res_dqn["Q_t"].shape == (25,)
    assert ppo_agent.cfg.num_uavs == 8


def test_main_phase0_cli(tmp_path: Path) -> None:
    rc = entry_main.main(["--scenario", "paper", "--phase", "0", "--run-id", "test_p0", "--output-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "test_p0" / "config.json").exists()


def test_paper_channel_and_dqn_faithfulness() -> None:
    cfg = SimConfig(scenario="paper", num_uavs=20, total_rbs=52, eval_steps=40, content_aware=False)
    ep = PaperChannelSimulator(cfg).generate(seed=42)
    assert ep.cqi_delay == 0
    assert np.array_equal(ep.cqi_true, ep.cqi_obs)
    assert np.allclose(ep.theta_k, 0.976)
    assert np.allclose(ep.beta_k, 143.2)
    # Check distance-dependent q_max bounds
    assert np.max(ep.cqi_true[:, 0:5, :]) <= 15
    assert np.max(ep.cqi_true[:, 5:10, :]) <= 11
    assert np.max(ep.cqi_true[:, 10:15, :]) <= 8
    assert np.max(ep.cqi_true[:, 15:20, :]) <= 5

    agent = BasePaperDQNAgent(cfg, seed=42)
    assert agent.state_dim == 2 + max(24, cfg.num_uavs)
    assert agent.policy_net.net[0].out_features == 256
    assert agent.policy_net.net[2].out_features == 256


def test_main_phase1_fast_cli(tmp_path: Path) -> None:
    rc = entry_main.main([
        "--scenario", "paper", "--phase", "1", "--fast",
        "--run-id", "test_p1", "--output-dir", str(tmp_path), "--no-show",
    ])
    assert rc == 0
    assert (tmp_path / "test_p1" / "paper_summary_10seeds.csv").exists()
    assert (tmp_path / "test_p1" / "paper_fig7_convergence.png").exists()


def test_a2g_mobility_power_cap_and_harq() -> None:
    from uav_opt.link import HARQTracker, apply_uplink_power_cap

    cfg = SimConfig(scenario="a2g", num_uavs=8, total_rbs=25, eval_steps=150, mobility_mode="waypoint", mobility_time_scale=25.0)
    ep = LAWNChannelSimulator(cfg).generate(seed=42)
    disp = np.linalg.norm(ep.positions[-1] - ep.positions[0], axis=1)
    assert np.all(disp > 10.0)  # UAVs move meaningfully during the episode

    # Uplink power cap reduces per-RB capacity when n_rb > power_ref_rbs
    x_hog = np.zeros((4, 20), dtype=int)
    x_hog[0, :] = 1
    r_true = np.full((4, 20), 4.0)
    r_capped = apply_uplink_power_cap(r_true, x_hog, power_ref_rbs=4.0)
    assert np.all(r_capped[0] < r_true[0])
    assert np.allclose(r_capped[1:], r_true[1:])

    # HARQ tracker retransmits and records latency
    harq = HARQTracker(num_uavs=4, max_retx=3, rtt_ttis=4, seed=42)
    for t in range(20):
        harq.step(t, np.array([1.0, 1.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0, 0.0]))
    p95_lat, mean_buf, drop_rate = harq.summary()
    assert p95_lat >= 1.0
    assert mean_buf >= 0.0
    assert 0.0 <= drop_rate <= 1.0


def test_main_phase2_fast_cli(tmp_path: Path) -> None:
    rc = entry_main.main([
        "--scenario", "a2g", "--phase", "2", "--fast",
        "--run-id", "test_p2", "--output-dir", str(tmp_path), "--no-show",
    ])
    assert rc == 0
    assert (tmp_path / "test_p2" / "benchmark_summary.csv").exists()
    assert (tmp_path / "test_p2" / "6_scalability_robustness_and_ablation.png").exists()


def test_c3_dp_mckp_and_lagrangian_bound() -> None:
    from uav_opt.inner_c3 import inner_layer_dp_mckp, inner_layer_lagrangian_bound

    rng = np.random.default_rng(7)
    K, N = 4, 12
    cqi = rng.integers(3, 14, size=(K, N))
    theta_k = np.full(K, 0.976)
    beta_k = np.full(K, 143.2)
    R_v_hist = np.zeros((10, K), dtype=float)
    bt = SimConfig().discrete_bitrates()

    q_dp, counts = inner_layer_dp_mckp(cqi, theta_k, beta_k, R_v_hist, t=0, bitrates_avail=bt)
    q_lag = inner_layer_lagrangian_bound(cqi, theta_k, beta_k, R_v_hist, t=0)
    assert np.sum(counts) == N
    assert q_lag >= q_dp - 1e-6

    # Compare against greedy base
    _, _, _, rv_base, _ = inner_layer_base(cqi, np.ones(K), bt)
    R_v_hist[0] = rv_base
    _, q_base, _ = compute_video_quality(R_v_hist, t=0, window_size=10, theta_k=theta_k, beta_k=beta_k)
    assert q_dp >= q_base - 1e-6


def test_c3_rbg_and_repair_monotonicity() -> None:
    rng = np.random.default_rng(123)
    K, N = 8, 24
    bt = SimConfig().discrete_bitrates()
    theta_k = np.full(K, 0.976)
    beta_k = np.full(K, 143.2)
    dists = np.array([400.0, 800.0, 1200.0, 1600.0] * 2)
    R_v_hist = np.zeros((10, K), dtype=float)

    for t in range(10):
        cqi = rng.integers(2, 15, size=(K, N))
        weights = rng.uniform(0.5, 2.0, size=K)
        x_no, _, _, rv_no, _ = inner_layer_bitrate_aware(
            cqi, weights, dists, theta_k, beta_k, R_v_hist, t, bt, enable_repair=False
        )
        x_rep, r_cqi_r, r_mcs_r, rv_rep, _ = inner_layer_bitrate_aware(
            cqi, weights, dists, theta_k, beta_k, R_v_hist, t, bt, enable_repair=True
        )
        assert np.all(np.sum(x_rep, axis=0) == 1)
        assert np.all(rv_rep <= r_mcs_r + 1e-9)
        assert np.all(r_mcs_r <= r_cqi_r + 1e-9)

        h_no = R_v_hist.copy()
        h_no[t] = rv_no
        h_rep = R_v_hist.copy()
        h_rep[t] = rv_rep
        _, q_no, _ = compute_video_quality(h_no, t, 10, theta_k, beta_k)
        _, q_rep, _ = compute_video_quality(h_rep, t, 10, theta_k, beta_k)
        assert q_rep >= q_no - 1e-9
        R_v_hist[t] = rv_rep

    # Contiguous RBG allocation (rbg_size=4)
    x_rbg, _, _, _, _ = inner_layer_base(rng.integers(1, 16, size=(K, N)), np.ones(K), bt, rbg_size=4)
    for g0 in range(0, N, 4):
        owners = np.argmax(x_rbg[:, g0 : g0 + 4], axis=0)
        assert np.all(owners == owners[0])


def test_c5_eesm_and_olla() -> None:
    from uav_opt.link import OLLAController, eesm_effective_se

    x = np.array([[1, 1, 1, 1]], dtype=int)
    r_cqi = np.array([[1.0, 2.0, 5.0, 6.0]])
    se_eff = eesm_effective_se(r_cqi, x, beta_eesm=1.5)
    assert 0.0 < se_eff[0] <= np.mean(r_cqi) + 1e-9

    olla = OLLAController(num_uavs=2, target_bler=0.10, step_up=0.05)
    for _ in range(50):
        olla.update(np.array([0.25, 0.0]), np.array([True, True]))
    assert olla.offsets[0] < 0.0  # High BLER backs off offset
    assert olla.offsets[1] > 0.0  # Zero BLER increases offset


def test_c1_c2_sac_td3_transformer_smoke() -> None:
    from uav_opt.agents.ppo import state_feat_dim
    from uav_opt.agents import (
        AttentionActorCritic,
        ChannelPredictorTransformer,
        train_offpolicy_agent,
    )

    cfg = SimConfig(
        num_uavs=6, total_rbs=25, eval_steps=20, ppo_episodes=2, ppo_episode_steps=15,
        lstm_epochs=2, predictor_type="transformer",
    )
    pred, stats = train_cqi_predictor(cfg, seed=42)
    assert isinstance(pred, ChannelPredictorTransformer)
    assert "movavg_mae" in stats

    # Plain MLP and scalar-alpha variants
    import torch
    x = torch.randn(2, 6, state_feat_dim(cfg))
    net_mlp = AttentionActorCritic(feat_dim=state_feat_dim(cfg), use_attention=False, scalar_alpha=True)
    mu, std, val = net_mlp(x)
    assert mu.shape == (2, 6)
    assert torch.allclose(mu[:, 0], mu[:, 1])  # Scalar alpha identical across UAVs

    sac_ag, sac_h = train_offpolicy_agent(cfg, algo="sac", predictor=pred, seed=42)
    td3_ag, td3_h = train_offpolicy_agent(cfg, algo="td3", predictor=pred, seed=42)
    assert len(sac_h) == 2 and len(td3_h) == 2
    assert sac_ag.act(np.zeros((6, state_feat_dim(cfg)), dtype=np.float32), deterministic=True)[0].shape == (6,)
    assert td3_ag.act(np.zeros((6, state_feat_dim(cfg)), dtype=np.float32), deterministic=True)[0].shape == (6,)


def test_segment_switch_rate_counts_segment_changes() -> None:
    from uav_opt.schedulers import segment_switch_rate

    bt = np.array([0.5, 1.0, 2.0])
    # Per-TTI jitter inside a segment must not count as encoder switches
    steady = np.tile(np.array([1.0, 1.1, 0.9, 1.05] * 25)[:, None], (3, 1))[:300]
    assert segment_switch_rate(steady, bt, seg_ttis=100) == 0.0
    # One real change (1.0 -> 2.0) at the segment boundary for the single UAV
    step = np.concatenate([np.full((100, 1), 1.0), np.full((100, 1), 2.0), np.full((100, 1), 2.0)])
    assert abs(segment_switch_rate(step, bt, seg_ttis=100, tti_ms=1.0) - 1 / 0.2) < 1e-9


def test_c3_baselines_run_and_respect_ofdma() -> None:
    from uav_opt.channel_paper import PaperChannelSimulator

    cfg = SimConfig(scenario="paper", cqi_delay_ttis=0, cqi_est_error_std=0.0, content_aware=False, eval_steps=60)
    ep = PaperChannelSimulator(cfg).generate(K=8, N=24, T=60, seed=3)
    for mode in ("PF + C3 Repair", "RR + C3 Repair"):
        res = evaluate_scheduler(ep, mode, cfg)
        assert np.all(res["x_hist"].sum(axis=1) == 1)  # every RB owned by exactly one UAV, every TTI
        assert np.all(res["R_v_hist"] <= res["R_mcs_hist"] + 1e-9)
        assert res["switches_per_sec_seg"] >= 0.0


def test_repair_isolation_baselines_and_monotone_planning() -> None:
    """'+ Filter (No Repair)' must run, respect OFDMA, and never beat its repaired twin on nominal planning."""
    from uav_opt.channel_paper import PaperChannelSimulator

    cfg = SimConfig(scenario="paper", cqi_delay_ttis=0, cqi_est_error_std=0.0, content_aware=False, eval_steps=80)
    ep = PaperChannelSimulator(cfg).generate(K=8, N=24, T=80, seed=5)
    for base in ("PF", "RR"):
        off = evaluate_scheduler(ep, f"{base} + Filter (No Repair)", cfg)
        on = evaluate_scheduler(ep, f"{base} + C3 Repair", cfg)
        assert np.all(off["x_hist"].sum(axis=1) == 1)
        assert np.all(off["R_v_hist"] <= off["R_mcs_hist"] + 1e-9)
        assert float(np.mean(on["Q_t"])) >= float(np.mean(off["Q_t"])) - 1e-6


def test_dual_ascent_is_symmetric_and_projected() -> None:
    from uav_opt.agents.ppo import update_duals

    cfg = SimConfig(outage_target=0.10, shortfall_target=0.02, lagrangian_lr=0.05)
    up_o, up_q = update_duals(cfg, 1.0, 1.0, mean_outage=0.5, mean_shortfall=0.5)
    dn_o, dn_q = update_duals(cfg, 1.0, 1.0, mean_outage=0.0, mean_shortfall=0.0)
    assert up_o > 1.0 and dn_o < 1.0
    assert up_q > 1.0 and dn_q < 1.0  # lambda_quality now also decreases when the constraint is met
    lo_o, lo_q = update_duals(cfg, 0.05, 0.0, mean_outage=0.0, mean_shortfall=0.0)
    assert lo_o == 0.05 and lo_q == 0.0  # projection onto [0.05, 4] and [0, 4]


def test_ppo_exploration_std_is_per_uav_and_all_learners_share_reward() -> None:
    import torch

    from uav_opt.agents import AttentionActorCritic, DDPGAgent, train_offpolicy_agent

    net = AttentionActorCritic()
    _, std, _ = net(torch.randn(2, 6, 10))
    assert std.shape == (2, 6)  # one exploration std per UAV, not a single shared scalar

    cfg = SimConfig(ppo_episodes=2, ppo_episode_steps=12, lstm_epochs=2)
    agent, hist = train_offpolicy_agent(cfg, algo="ddpg", predictor=None, seed=1)
    assert isinstance(agent, DDPGAgent)
    for col in ("ddpg_reward", "ppo_reward_ma", "ppo_outage", "ppo_alpha_close", "lambda_outage"):
        assert col in hist.columns


def test_update_duals_ignores_infeasible_outage_target():
    from uav_opt.agents.ppo import update_duals
    cfg = SimConfig()
    # Reference already has 30% outage: a 25% outage must not push lambda_outage up
    up, _ = update_duals(cfg, 1.0, 0.0, mean_outage=0.25, mean_shortfall=0.0, ref_outage=0.30)
    assert up < 1.0
    # Without a reference, the same outage is above the 10% target and raises lambda_outage
    up2, _ = update_duals(cfg, 1.0, 0.0, mean_outage=0.25, mean_shortfall=0.0, ref_outage=0.0)
    assert up2 > 1.0


def test_phase4_figures_from_saved_csvs(tmp_path):
    import pandas as pd
    from uav_opt.experiments.phase4_figures import generate_phase4_figures
    pd.DataFrame({
        "algorithm": ["A", "B"], "mean_quality": [1.0, 2.0], "ci95_quality": [0.1, float("nan")],
    }).to_csv(tmp_path / "phase4_main_benchmark_10seeds.csv", index=False)
    paths = generate_phase4_figures(tmp_path)
    assert [p.name for p in paths] == ["fig_phase4_benchmark.png"]
    assert paths[0].exists()


def test_harq_retransmissions_occupy_resource_blocks():
    from uav_opt.link import HARQTracker
    harq = HARQTracker(num_uavs=2, max_retx=3, rtt_ttis=4, seed=1)
    # A certain failure (bler = 1) at t=0 on 3 RBs is retransmitted at t=4 on the same 3 RBs
    harq.step(0, np.array([2.0, 0.0]), np.array([1.0, 0.0]), rbs=np.array([3, 0]))
    assert harq.due_rbs(3) == 0
    assert harq.due_rbs(4) == 3


def test_harq_rb_usage_lowers_quality_versus_free_retransmissions():
    from dataclasses import replace
    cfg = SimConfig(scenario="a2g")
    sim = LAWNChannelSimulator(cfg)
    ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=150, seed=42)
    q = {}
    for uses in (False, True):
        res = evaluate_scheduler(ep, "Proportional Fair (PF)", replace(cfg, harq_uses_rbs=uses))
        q[uses] = float(np.mean(res["Q_t"][20:]))
        assert res["x_hist"].sum(axis=1).max() <= cfg.total_rbs
    assert q[True] < q[False]


def test_fit_theta_beta_recovers_known_curve():
    from uav_opt.experiments.fit_video_quality import fit_theta_beta
    r = np.linspace(0.33, 10.0, 30)
    q = 0.976 * np.log10(143.2 * r) + np.random.default_rng(0).normal(0.0, 0.01, r.size)
    theta, beta, rmse = fit_theta_beta(r, q)
    assert abs(theta - 0.976) < 0.05
    assert abs(beta - 143.2) / 143.2 < 0.15
    assert rmse < 0.05

def test_phase4_checkpoint_resume_skips_saved_models(tmp_path):
    from uav_opt.experiments import phase4_eval as p4
    calls = []

    def fn(x):
        calls.append(x)
        return {"v": x}

    assert p4._ckpt_call(tmp_path, "a", fn, 3) == {"v": 3}
    assert p4._ckpt_call(tmp_path, "a", fn, 99) == {"v": 3}  # loaded from disk, not recomputed
    assert calls == [3]
    assert p4._ckpt_call(None, "a", fn, 5) == {"v": 5}  # no checkpoint dir: always compute


def test_seed_rr_frac_keeps_ofdma_and_changes_start() -> None:
    rng = np.random.default_rng(5)
    K, N = 8, 24
    bt = SimConfig().discrete_bitrates()
    theta_k, beta_k = np.full(K, 0.976), np.full(K, 143.2)
    dists = np.array([400.0, 800.0, 1200.0, 1600.0] * 2)
    R_v_hist = np.zeros((4, K), dtype=float)
    cqi = rng.integers(2, 15, size=(K, N))
    w = np.array([8.0, 1, 1, 1, 1, 1, 1, 1])  # one UAV dominates the weighted argmax
    x0 = inner_layer_bitrate_aware(cqi, w, dists, theta_k, beta_k, R_v_hist, 0, bt, enable_repair=False)[0]
    x1 = inner_layer_bitrate_aware(
        cqi, w, dists, theta_k, beta_k, R_v_hist, 0, bt, enable_repair=False, seed_rr_frac=0.75
    )[0]
    assert np.all(x1.sum(axis=0) == 1)
    assert x1.sum(axis=1).max() < x0.sum(axis=1).max()  # RR share caps the dominant UAV's RBs
    xr = inner_layer_bitrate_aware(
        cqi, w, dists, theta_k, beta_k, R_v_hist, 0, bt, enable_repair=True, seed_rr_frac=0.75
    )[0]
    assert np.all(xr.sum(axis=0) == 1)


def test_load_video_profiles_roundtrip_and_validation(tmp_path) -> None:
    from uav_opt import tables

    saved = dict(tables.VIDEO_COMPLEXITY_PROFILES)
    try:
        good = tmp_path / "p.json"
        good.write_text(json.dumps({"A": {"theta": 0.9, "beta": 120.0}}), encoding="utf-8")
        assert tables.load_video_profiles(str(good)) == {"A": (0.9, 120.0)}
        bad = tmp_path / "b.json"
        bad.write_text(json.dumps({"A": {"theta": -1.0, "beta": 120.0}}), encoding="utf-8")
        with pytest.raises(ValueError):
            tables.load_video_profiles(str(bad))
    finally:
        tables.VIDEO_COMPLEXITY_PROFILES.clear()
        tables.VIDEO_COMPLEXITY_PROFILES.update(saved)


def test_rb_cap_keeps_ofdma_and_bounds_every_uav() -> None:
    rng = np.random.default_rng(9)
    K, N = 8, 24
    bt = SimConfig().discrete_bitrates()
    theta_k, beta_k = np.full(K, 0.976), np.full(K, 143.2)
    dists = np.array([400.0, 800.0, 1200.0, 1600.0] * 2)
    R_v_hist = np.zeros((4, K), dtype=float)
    cqi = rng.integers(2, 15, size=(K, N))
    w = np.array([8.0, 1, 1, 1, 1, 1, 1, 1])  # one UAV dominates the weighted argmax
    x_free = inner_layer_bitrate_aware(cqi, w, dists, theta_k, beta_k, R_v_hist, 0, bt, enable_repair=False)[0]
    x_cap = inner_layer_bitrate_aware(
        cqi, w, dists, theta_k, beta_k, R_v_hist, 0, bt, enable_repair=False, rb_cap_factor=1.0
    )[0]
    assert np.all(x_cap.sum(axis=0) == 1)  # OFDMA: every RB has exactly one owner
    assert x_cap.sum(axis=1).max() <= int(np.ceil(N / K))
    assert x_free.sum(axis=1).max() > x_cap.sum(axis=1).max()
    x_rep = inner_layer_bitrate_aware(
        cqi, w, dists, theta_k, beta_k, R_v_hist, 0, bt, enable_repair=True, rb_cap_factor=1.0
    )[0]
    assert np.all(x_rep.sum(axis=0) == 1)
    x_off = inner_layer_bitrate_aware(
        cqi, w, dists, theta_k, beta_k, R_v_hist, 0, bt, enable_repair=False, rb_cap_factor=0.0
    )[0]
    assert np.array_equal(x_off, x_free)  # factor 0 reproduces the old behaviour exactly


def test_content_profiles_hetero_dynamic_and_channel_independence() -> None:
    from uav_opt.video import build_content_profiles

    th0, bt0, _ = build_content_profiles(9, 40, hetero=0.0)
    assert np.allclose(th0, th0[0, 0]) and np.allclose(bt0, bt0[0, 0])  # hetero 0: every UAV identical
    th1, _, _ = build_content_profiles(9, 40, hetero=1.0)
    th2, _, _ = build_content_profiles(9, 40, hetero=2.0)
    assert th2[0].std() > th1[0].std() > 0.0
    a, _, _ = build_content_profiles(9, 400, hetero=1.0, dynamic=True, dwell_ttis=20, seed=3)
    b, _, _ = build_content_profiles(9, 400, hetero=1.0, dynamic=True, dwell_ttis=20, seed=3)
    assert np.array_equal(a, b) and not np.allclose(a[0], a[-1])  # reproducible, and scenes do change
    cfg_a = SimConfig(num_uavs=6, total_rbs=12, eval_steps=30, content_hetero=0.0)
    cfg_b = SimConfig(num_uavs=6, total_rbs=12, eval_steps=30, content_hetero=2.0, content_dynamic=True)
    e1 = LAWNChannelSimulator(cfg_a).generate(K=6, N=12, T=30, seed=5)
    e2 = LAWNChannelSimulator(cfg_b).generate(K=6, N=12, T=30, seed=5)
    assert np.array_equal(e1.cqi_obs, e2.cqi_obs) and np.array_equal(e1.cqi_true, e2.cqi_true)


def test_visible_profiles_separate_from_true_profiles() -> None:
    cfg = SimConfig(num_uavs=6, total_rbs=12, eval_steps=40, content_hetero=1.5, content_dynamic=True, content_dwell_ttis=10)
    ep = LAWNChannelSimulator(cfg).generate(K=6, N=12, T=40, seed=8)
    th_true, bt_true = ep.true_profiles()
    th_u, bt_u = ep.visible_profiles(20, content_aware=False)
    assert np.allclose(th_u, 0.976) and np.allclose(bt_u, 143.2)  # unaware: generic profile
    th_a, _ = ep.visible_profiles(20, content_aware=True)
    assert np.array_equal(th_a, th_true[20])
    th_d, _ = ep.visible_profiles(20, content_aware=True, delay=7)
    assert np.array_equal(th_d, th_true[13])  # delayed report: the profile as of t - delay
    # The scored quality is the same world for aware and unaware schedulers: only visibility differs.
    for aware in (True, False):
        ep_x = LAWNChannelSimulator(cfg).generate(K=6, N=12, T=40, seed=8)
        assert np.array_equal(ep_x.true_profiles()[0], th_true)
        r = evaluate_scheduler(ep_x, "PF + C3 Repair", replace_cfg(cfg, content_aware=aware))
        assert r["Q_tk"].shape == (40, 6)


def test_rich_state_shapes_and_decision_time_only() -> None:
    from uav_opt.agents.ppo import RICH_EXTRA_DIM, STATE_FEAT_DIM, RichStateTracker, state_feat_dim

    cfg = SimConfig(num_uavs=6, total_rbs=12, eval_steps=30, ppo_rich_state=True)
    assert state_feat_dim(cfg) == STATE_FEAT_DIM + RICH_EXTRA_DIM
    assert state_feat_dim(SimConfig(ppo_rich_state=False)) == STATE_FEAT_DIM
    bt = cfg.discrete_bitrates()
    tr = RichStateTracker(cfg, 6, 12, bt)
    f0 = tr.features(np.full(6, 0.976), np.full(6, 0.5))
    assert f0.shape == (6, RICH_EXTRA_DIM)
    x = np.zeros((6, 12), dtype=int)
    x[np.arange(12) % 6, np.arange(12)] = 1
    tr.update(np.full(6, 1.0), np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0]), x, np.array([1.0, 0.1, 1.0, 1.0, 1.0, 1.0]))
    f1 = tr.features(np.full(6, 0.976), np.full(6, 0.5))
    assert f1[1, 2] > f1[0, 2]  # the UAV in outage last TTI shows higher recent-outage
    assert f1[1, 5] > 0.0  # and a quality shortfall
    ep = LAWNChannelSimulator(cfg).generate(K=6, N=12, T=30, seed=2)
    agent = AttentionPPOAgent(cfg)
    s = AttentionPPOAgent.build_uav_state(ep, 3, np.full(6, 8.0), np.full(6, 0.5), np.full(6, 0.1), 12, extra=f1)
    assert s.shape == (6, STATE_FEAT_DIM + RICH_EXTRA_DIM)
    a, _, _, _ = agent.act(s, deterministic=True)
    assert a.shape == (6,)


def test_ppo_credit_modes_conserve_fleet_sum() -> None:
    from uav_opt.agents.ppo import shaped_reward

    K = 5
    Q = np.array([1.0, 2.0, 1.5, 0.8, 1.2])
    Qr = np.array([1.1, 1.0, 1.5, 1.0, 1.0])
    Rv = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
    out = {}
    for mode in ("fleet", "own", "mixed"):
        cfg = SimConfig(ppo_credit=mode)
        out[mode] = shaped_reward(cfg, Q, Qr, Rv, Rv, 0.0, 0.0)[0]
    assert np.allclose(out["fleet"], out["fleet"][0])  # shared credit
    assert not np.allclose(out["own"], out["own"][0])  # per-UAV credit separates UAVs
    assert np.isclose(out["own"].sum(), out["fleet"].sum()) and np.isclose(out["mixed"].sum(), out["fleet"].sum())


def test_predictor_diverse_training_and_condition_eval() -> None:
    from uav_opt.agents.predictor import _train_episode_cfgs, evaluate_predictor_conditions

    cfg = SimConfig(num_uavs=6, total_rbs=12, lstm_epochs=2, predictor_train_diverse=True, predictor_train_episodes=3)
    cfgs = _train_episode_cfgs(cfg, 3, seed=1)
    assert len(cfgs) == 3 and any(c.cqi_delay_ttis != cfg.cqi_delay_ttis or c.uav_speed_mps != cfg.uav_speed_mps for c in cfgs)
    assert _train_episode_cfgs(replace_cfg(cfg, predictor_train_diverse=False), 3, 1) == [replace_cfg(cfg, predictor_train_diverse=False)] * 3
    model, stats = train_cqi_predictor(cfg, seed=4)
    rows = evaluate_predictor_conditions(model, cfg, [{}, {"cqi_delay_ttis": 3}], (1, 2), T=60)
    assert {r["predictor"] for r in rows} == {"model", "persistence", "moving_average"}
    assert all(f"mae_h{h}" in rows[0] for h in range(cfg.predictor_horizon))


def test_forecast_uses_only_past_reports() -> None:
    from uav_opt.agents.predictor import predict_cqi_horizon

    cfg = SimConfig(num_uavs=6, total_rbs=12, eval_steps=40)
    model = ChannelPredictorLSTM(input_dim=5, hidden_dim=8, horizon=3)
    ep = LAWNChannelSimulator(cfg).generate(K=6, N=12, T=40, seed=6)
    f1 = predict_cqi_horizon(model, ep, cfg.lstm_history)
    ep.cqi_obs[25:] = 1  # corrupt every report from TTI 25 onwards
    f2 = predict_cqi_horizon(model, ep, cfg.lstm_history)
    assert np.allclose(f1[:25], f2[:25])  # forecasts before TTI 25 cannot depend on later reports


def test_c1_priority_gain_and_c2_uncertainty_heads() -> None:
    from uav_opt.agents.predictor import effective_cqi_forecast, predict_cqi_with_uncertainty

    cfg = SimConfig(
        num_uavs=6, total_rbs=12, eval_steps=30, lstm_epochs=2,
        ppo_episodes=2, ppo_episode_steps=12, ppo_priority_gain=0.5,
    )
    model, _ = train_cqi_predictor(cfg, seed=3)
    ep = LAWNChannelSimulator(cfg).generate(K=6, N=12, T=30, seed=3)
    ph, pu = predict_cqi_with_uncertainty(model, ep, cfg.lstm_history)
    assert ph.shape == (30, 6, cfg.predictor_horizon)
    assert pu.shape == (30, 6, cfg.predictor_horizon)
    assert np.all(pu > 0.0)
    pm, ps = effective_cqi_forecast(ph, pu, cfg.predictor_multistep_blend)
    assert pm.shape == (30, 6) and ps.shape == (30, 6)

    agent = AttentionPPOAgent(cfg, seed=3)
    s = AttentionPPOAgent.build_uav_state(
        ep, 5, pm[5], np.full(6, 0.5), np.full(6, 1.0 / 6.0), 12,
        extra=np.zeros((6, 6), dtype=np.float32),
    )
    alphas, prio, raw, lp, val = agent.act_with_priority(s, deterministic=False)
    assert alphas.shape == (6,) and prio.shape == (6,) and raw.shape == (6, 2)
    assert np.all(prio >= np.exp(-0.5) - 1e-6) and np.all(prio <= np.exp(0.5) + 1e-6)


def test_c2_gru_ridge_and_aci_causality() -> None:
    from uav_opt.agents.predictor import (
        AdaptiveConformalCalibrator,
        ChannelPredictorGRU,
        ChannelPredictorRidge,
        calibrate_episode_forecasts,
        effective_cqi_forecast,
        predict_cqi_with_uncertainty,
    )

    cfg = SimConfig(
        num_uavs=6, total_rbs=16, eval_steps=50, lstm_epochs=2,
        predictor_type="gru", predictor_train_episodes=2, conformal_enabled=True,
    )
    gru, stats_g = train_cqi_predictor(cfg, seed=7)
    assert isinstance(gru, ChannelPredictorGRU)
    assert stats_g["predictor_type"] == "gru"

    cfg_r = replace_cfg(cfg, predictor_type="ridge")
    ridge, stats_r = train_cqi_predictor(cfg_r, seed=7)
    assert isinstance(ridge, ChannelPredictorRidge)
    assert stats_r["predictor_type"] == "ridge"

    ep = LAWNChannelSimulator(cfg).generate(K=6, N=16, T=50, seed=11)
    for mdl in (gru, ridge):
        f1, u1 = predict_cqi_with_uncertainty(mdl, ep, cfg.lstm_history)
        pm1, ps1 = effective_cqi_forecast(f1, u1, cfg.predictor_multistep_blend)
        cal1, tr1, cov1, _ = calibrate_episode_forecasts(pm1, ps1, ep, cfg)
        assert cal1.shape == (50, 6) and tr1.shape == (50, 6)
        assert 0.0 <= cov1 <= 100.0
        # Strict causality: corrupting future CQI reports cannot affect past forecasts or calibration
        ep_mod = LAWNChannelSimulator(cfg).generate(K=6, N=16, T=50, seed=11)
        ep_mod.cqi_obs[30:] = 1
        f2, u2 = predict_cqi_with_uncertainty(mdl, ep_mod, cfg.lstm_history)
        pm2, ps2 = effective_cqi_forecast(f2, u2, cfg.predictor_multistep_blend)
        cal2, _, _, _ = calibrate_episode_forecasts(pm2, ps2, ep_mod, cfg)
        assert np.allclose(f1[:30], f2[:30])
        assert np.allclose(cal1[:30], cal2[:30])

    # ACI raises delta when persistent overshoot occurs
    aci = AdaptiveConformalCalibrator(num_uavs=4, target_miscoverage=0.15, lr=0.05)
    for _ in range(15):
        aci.update(np.full(4, 10.0), np.full(4, 6.0))
    assert np.all(aci.delta > 2.0) and np.all(aci.trust < 0.8)


def test_c1_twotimescale_lyapunov_and_c4_metrics() -> None:
    from uav_opt.agents.predictor import train_cqi_predictor

    cfg = SimConfig(
        num_uavs=8, total_rbs=24, eval_steps=60, lstm_epochs=2,
        predictor_type="ridge", predictor_train_episodes=2, outer_interval=5,
    )
    pred, _ = train_cqi_predictor(cfg, seed=5)
    ep = LAWNChannelSimulator(cfg).generate(K=8, N=24, T=60, seed=19)
    res = evaluate_scheduler(ep, "Lyapunov-MU + C2-ACI + C3", cfg, predictor=pred)
    assert np.all(res["x_hist"].sum(axis=1) <= cfg.total_rbs)
    assert res["outer_ms_per_tti"] < 0.2
    for key in ("aoi_mean_ms", "aoi_p95_ms", "q_high", "q_low", "weighted_qoe", "waste_selected_mbps", "p99_ms_per_tti", "conformal_coverage_pct"):
        assert key in res


def replace_cfg(cfg: SimConfig, **kw) -> SimConfig:
    from dataclasses import replace

    return replace(cfg, **kw)

