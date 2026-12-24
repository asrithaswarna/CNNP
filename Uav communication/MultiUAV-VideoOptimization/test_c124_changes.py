"""Focused regression checks for C1, C2 and C4."""

import unittest
from dataclasses import replace

import numpy as np
import torch

from uav_opt.agents.ppo import AttentionPPOAgent, learned_priority_weights
from uav_opt.agents.predictor import ChannelPredictorLSTM, predict_cqi_with_uncertainty
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.video import content_priority_multiplier


class C124Tests(unittest.TestCase):
    def test_retention_shrinks_alpha_variation(self):
        cfg = SimConfig(ppo_per_uav_retention=0.5)
        agent = AttentionPPOAgent(cfg)
        state = np.random.default_rng(1).random((4, 10 + 6), dtype=np.float32)
        half, _, *_ = agent.act_with_priority(state, deterministic=True)
        agent.cfg = replace(cfg, ppo_per_uav_retention=1.0)
        full, _, *_ = agent.act_with_priority(state, deterministic=True)
        np.testing.assert_allclose(half, full.mean() + 0.5 * (full - full.mean()), atol=1e-6)

    def test_relative_priority_is_rate_unit_invariant(self):
        cfg = SimConfig()
        rate = np.array([0.5, 1.0, 2.0])
        alpha = np.array([0.6, 1.0, 1.4])
        theta = np.full(3, cfg.theta_base)
        beta = np.full(3, cfg.beta_base)
        # Disable content deficit to isolate the rate scaling property.
        cfg = replace(cfg, quality_priority_gain=0.0)
        a = learned_priority_weights(rate, alpha, np.ones(3), theta, beta, cfg)
        b = learned_priority_weights(rate * 1000, alpha, np.ones(3), theta, beta, cfg)
        np.testing.assert_allclose(a / a.sum(), b / b.sum())

    def test_quality_deficit_uses_visible_beta(self):
        weights = content_priority_multiplier(np.ones(2), np.ones(2), np.array([20., 200.]), 1., 2., 1.)
        self.assertGreater(weights[0], weights[1])

    def test_mission_priority_only_changes_opt_in_weights(self):
        theta = np.array([0.8, 0.976, 1.2])
        beta = np.full(3, 143.2)
        base = content_priority_multiplier(np.ones(3), theta, beta, 0.976, 2., 0.)
        weighted = content_priority_multiplier(np.ones(3), theta, beta, 0.976, 2., 0.,
                                               mission_priority=True)
        np.testing.assert_allclose(weighted / base, [0.7, 1., 2.])

    def test_zero_forecast_gain_returns_persistence(self):
        cfg = SimConfig(num_uavs=3, total_rbs=8)
        ep = LAWNChannelSimulator(cfg).generate(K=3, N=8, T=20, seed=123)
        model = ChannelPredictorLSTM(horizon=2)
        model.forecast_gain = np.zeros(2, dtype=np.float32)
        pred, _ = predict_cqi_with_uncertainty(model, ep, history_len=4)
        expected = np.repeat(ep.cqi_obs.mean(axis=2)[:, :, None], 2, axis=2)
        np.testing.assert_allclose(pred, expected, atol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
