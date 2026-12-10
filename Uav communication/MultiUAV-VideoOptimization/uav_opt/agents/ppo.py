"""Contribution C1 + C2 + C4: Per-UAV Attention/MLP PPO Agent."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from uav_opt.agents.predictor import predict_cqi_sequence
from uav_opt.channel_a2g import ChannelEpisode, LAWNChannelSimulator
from uav_opt.config import SimConfig, set_global_seed
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import OLLAController
from uav_opt.metrics import jain_fairness_index
from uav_opt.video import compute_video_quality


# Per-UAV state layout: CQI, trend, predicted CQI, R_bar, RB share,
# distance, elevation, theta, beta, total RBs. Shared by PPO, SAC, TD3, and DDPG.
STATE_FEAT_DIM = 10


class RunningNorm:
    """Welford online mean/std normalizer for rewards."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=float).ravel()
        for v in arr:
            self.count += 1
            delta = v - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (v - self.mean)

    @property
    def std(self) -> float:
        if self.count < 2:
            return 1.0
        return max(math.sqrt(self.m2 / (self.count - 1)), 1e-4)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


class FastSelfAttention(nn.Module):
    """Fast CPU-friendly Multi-Head Self-Attention (permutation-invariant across K)."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        qkv = self.qkv(x).view(B, K, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, K, D)
        return self.proj(out)


class AttentionActorCritic(nn.Module):
    """Permutation-invariant Shared-Encoder + optional Self-Attention Actor-Critic (C1 & C2)."""

    def __init__(
        self,
        feat_dim: int = STATE_FEAT_DIM,
        embed_dim: int = 32,
        num_heads: int = 4,
        alpha_max: float = 2.0,
        use_attention: bool = True,
        scalar_alpha: bool = False,
    ) -> None:
        super().__init__()
        self.alpha_max = alpha_max
        self.use_attention = use_attention
        self.scalar_alpha = scalar_alpha

        self.encoder = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
        )
        self.attn = FastSelfAttention(embed_dim, num_heads) if use_attention else None
        self.norm = nn.LayerNorm(embed_dim)
        self.actor_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.log_std = nn.Parameter(torch.full((1,), -0.8))
        self.critic_head = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # state: (B, K, feat_dim)
        h = self.encoder(state)
        if self.attn is not None:
            ctx = self.attn(h)
        else:
            # Plain MLP ablation: mean-pool fleet context without attention
            ctx = h.mean(dim=1, keepdim=True).expand_as(h)
        z = self.norm(h + ctx)
        raw_mu = self.actor_head(torch.cat([h, ctx], dim=-1)).squeeze(-1)
        if self.scalar_alpha:
            raw_mu = raw_mu.mean(dim=1, keepdim=True).expand_as(raw_mu)
        std = torch.exp(torch.clamp(self.log_std, -2.0, 0.3))
        value = self.critic_head(z).squeeze(-1)
        return raw_mu, std, value


class AttentionPPOAgent:
    """PPO-Clip Agent outputting continuous per-UAV (or scalar) priority exponents alpha_{t,k}."""

    def __init__(self, cfg: SimConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.net = AttentionActorCritic(
            feat_dim=STATE_FEAT_DIM,
            embed_dim=cfg.ppo_embed_dim,
            num_heads=cfg.ppo_num_heads,
            alpha_max=cfg.ppo_alpha_max,
            use_attention=cfg.use_attention,
            scalar_alpha=cfg.ppo_scalar_alpha,
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.ppo_lr)
        self.reward_norm = RunningNorm()
        self.lambda_outage = float(cfg.ppo_outage_penalty)
        self.lambda_quality = 0.0

    @staticmethod
    def build_uav_state(
        ep: ChannelEpisode,
        t: int,
        pred_cqi_t: np.ndarray,
        r_bar_prev: np.ndarray,
        last_rb_share: np.ndarray,
        N: int,
        obs_mean_t: Optional[np.ndarray] = None,
        obs_mean_prev: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Construct the (K, 10) permutation-invariant per-UAV state matrix.

        Columns are mean CQI, CQI trend, predicted CQI, recent bitrate, last RB share,
        distance, elevation, video-class theta, video-class beta, and total RB count.
        """
        K = ep.cqi_obs.shape[1]
        obs_cqi = (np.mean(ep.cqi_obs[t], axis=1) / 15.0) if obs_mean_t is None else obs_mean_t
        state = np.empty((K, STATE_FEAT_DIM), dtype=np.float32)
        state[:, 0] = obs_cqi
        if t > 0:
            prev_m = (np.mean(ep.cqi_obs[t - 1], axis=1) / 15.0) if obs_mean_prev is None else obs_mean_prev
            state[:, 1] = (obs_cqi - prev_m) * 3.0
        else:
            state[:, 1] = 0.0
        state[:, 2] = pred_cqi_t * (1.0 / 15.0)
        state[:, 3] = np.clip(r_bar_prev * 0.2, 0.0, 2.0)
        state[:, 4] = last_rb_share
        state[:, 5] = ep.distances_2d[t] * (1.0 / 1600.0)
        state[:, 6] = ep.elev_rad[t] * (2.0 / math.pi)
        state[:, 7] = ep.theta_k * (1.0 / 1.2)
        state[:, 8] = ep.beta_k * (1.0 / 200.0)
        state[:, 9] = N / 106.0
        return state

    def act(self, state_np: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample (or evaluate mean) per-UAV continuous priority exponents alpha_{t,k}."""
        s_t = torch.from_numpy(state_np).unsqueeze(0)
        if self.net.training:
            self.net.eval()
        with torch.inference_mode():
            raw_mu, std, val = self.net(s_t)
            if deterministic:
                alphas = (self.cfg.ppo_alpha_max * torch.sigmoid(raw_mu)).squeeze(0).numpy()
                zeros = np.zeros_like(alphas)
                return alphas, raw_mu.squeeze(0).numpy(), zeros, val.squeeze(0).numpy()
            dist = torch.distributions.Normal(raw_mu, std)
            z_sample = dist.sample()
            log_prob = dist.log_prob(z_sample).squeeze(0).numpy()
            alphas = (self.cfg.ppo_alpha_max * torch.sigmoid(z_sample)).squeeze(0).numpy()
        return alphas, z_sample.squeeze(0).numpy(), log_prob, val.squeeze(0).numpy()

    def update(self, trajectory: List[Dict[str, Any]], last_val: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """Run per-UAV PPO-Clip policy and value updates with vectorized GAE."""
        rewards = np.asarray([step["reward"] for step in trajectory], dtype=np.float32)
        values = np.asarray([step["value"] for step in trajectory], dtype=np.float32)
        T_ep, K = rewards.shape
        advantages = np.zeros((T_ep, K), dtype=np.float32)
        gae = np.zeros(K, dtype=np.float32)
        v_boot = np.zeros(K, dtype=np.float32) if last_val is None else last_val.astype(np.float32)
        for i in reversed(range(T_ep)):
            next_v = values[i + 1] if i + 1 < T_ep else v_boot
            delta = rewards[i] + self.cfg.ppo_gamma * next_v - values[i]
            gae = delta + self.cfg.ppo_gamma * self.cfg.ppo_gae_lambda * gae
            advantages[i] = gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states_t = torch.from_numpy(np.asarray([s["state"] for s in trajectory], dtype=np.float32))
        actions_t = torch.from_numpy(np.asarray([s["action"] for s in trajectory], dtype=np.float32))
        old_lp_t = torch.from_numpy(np.asarray([s["log_prob"] for s in trajectory], dtype=np.float32))
        adv_t = torch.from_numpy(advantages)
        ret_t = torch.from_numpy(returns)

        self.net.train()
        p_losses: List[float] = []
        v_losses: List[float] = []
        for _ in range(self.cfg.ppo_epochs):
            raw_mu, std, val = self.net(states_t)
            dist = torch.distributions.Normal(raw_mu, std)
            new_lp = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.cfg.ppo_clip_eps, 1.0 + self.cfg.ppo_clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean() - self.cfg.ppo_entropy_coef * entropy
            value_loss = nn.functional.mse_loss(val, ret_t)
            total_loss = policy_loss + 0.5 * value_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()

            p_losses.append(float(policy_loss.item()))
            v_losses.append(float(value_loss.item()))
        return float(np.mean(p_losses)), float(np.mean(v_losses))


def train_attention_ppo(
    cfg: SimConfig,
    predictor: Optional[nn.Module],
    seed: int = 42,
) -> Tuple[AttentionPPOAgent, pd.DataFrame]:
    """Train C1+C2+C4 PPO using fresh randomized episodes and online Lagrangian multiplier."""
    torch.set_num_threads(1)
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    agent = AttentionPPOAgent(cfg, seed=seed)
    sim = LAWNChannelSimulator(cfg)
    bitrates = cfg.discrete_bitrates()

    k_choices = (8, 12, 16, 20)
    n_choices = (25, 36, 52, 79)
    records: List[Dict[str, float]] = []

    for ep_idx in range(1, cfg.ppo_episodes + 1):
        k_dr = int(rng.choice(k_choices))
        n_dr = int(rng.choice(n_choices))
        ep = sim.generate(K=k_dr, N=n_dr, T=cfg.ppo_episode_steps, seed=seed + 5000 + ep_idx)
        pred_cqi = (
            predict_cqi_sequence(predictor, ep, cfg.lstm_history)
            if (predictor is not None and cfg.use_predictor)
            else np.mean(ep.cqi_obs, axis=2)
        )
        obs_m_all = np.mean(ep.cqi_obs, axis=2) / 15.0

        T, K, N = ep.cqi_obs.shape
        R_v_hist = np.zeros((T, K), dtype=float)
        R_v_ref_hist = np.zeros((T, K), dtype=float)
        last_rb_share = np.full(K, 1.0 / K, dtype=float)
        olla = (
            OLLAController(K, target_bler=cfg.olla_target_bler, step_up=cfg.olla_step_up)
            if cfg.olla_enabled
            else None
        )
        olla_ref = (
            OLLAController(K, target_bler=cfg.olla_target_bler, step_up=cfg.olla_step_up)
            if cfg.olla_enabled
            else None
        )

        trajectory: List[Dict[str, Any]] = []
        ep_reward = 0.0
        ep_alphas = []
        ep_outages = []
        ep_shortfalls = []

        for t in range(T):
            st = max(0, t - cfg.window_size_t0)
            r_bar_prev = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(np.mean(R_v_hist[st:t], axis=0), cfg.rbar_floor)
            r_bar_ref = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(np.mean(R_v_ref_hist[st:t], axis=0), cfg.rbar_floor)
            pred_in = pred_cqi[t] if (predictor is not None and cfg.use_predictor and cfg.predictor_in_weights) else None
            state_t = agent.build_uav_state(
                ep, t, pred_cqi[t], r_bar_prev, last_rb_share, N,
                obs_mean_t=obs_m_all[t], obs_mean_prev=obs_m_all[t - 1] if t > 0 else None,
            )
            alphas, raw_act, log_p, val = agent.act(state_t, deterministic=False)
            ep_alphas.append(alphas)

            weights = (r_bar_prev ** (-alphas)) * (ep.theta_k / cfg.theta_base)
            x_tk, _, _, R_v, bler = inner_layer_bitrate_aware(
                ep.cqi_obs[t],
                weights,
                ep.distances_2d[t],
                ep.theta_k,
                ep.beta_k,
                R_v_hist,
                t,
                bitrates,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0,
                var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_in,
                cqi_true_t=ep.cqi_true[t],
                enable_repair=cfg.enable_repair,
                obs_mean_cqi=obs_m_all[t] * 15.0,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=cfg.uplink_power_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=cfg.eesm_mcs,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla.offsets if olla is not None else None,
                rbg_size=cfg.rbg_size,
            )
            if olla is not None:
                olla.update(bler, np.sum(x_tk, axis=1) > 0, rng=rng)

            # Reference PF+C3 (alpha=1.0) baseline to make reward invariant to random (K, N)
            w_ref = (r_bar_ref ** (-1.0)) * (ep.theta_k / cfg.theta_base)
            x_ref, _, _, R_v_ref, bler_ref = inner_layer_bitrate_aware(
                ep.cqi_obs[t],
                w_ref,
                ep.distances_2d[t],
                ep.theta_k,
                ep.beta_k,
                R_v_ref_hist,
                t,
                bitrates,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0,
                var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_in,
                cqi_true_t=ep.cqi_true[t],
                enable_repair=cfg.enable_repair,
                obs_mean_cqi=obs_m_all[t] * 15.0,
                bler_steepness=cfg.bler_steepness,
                uplink_power_cap=cfg.uplink_power_cap,
                power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=cfg.eesm_mcs,
                eesm_beta=cfg.eesm_beta,
                olla_offsets=olla_ref.offsets if olla_ref is not None else None,
                rbg_size=cfg.rbg_size,
            )
            if olla_ref is not None:
                olla_ref.update(bler_ref, np.sum(x_ref, axis=1) > 0, rng=rng)

            R_v_hist[t] = R_v
            R_v_ref_hist[t] = R_v_ref
            last_rb_share = np.sum(x_tk, axis=1) / float(N)
            Q_tk, Q_t, _ = compute_video_quality(R_v_hist, t, cfg.window_size_t0, ep.theta_k, ep.beta_k)
            Q_tk_ref, Q_t_ref, _ = compute_video_quality(R_v_ref_hist, t, cfg.window_size_t0, ep.theta_k, ep.beta_k)

            outage_k = (R_v <= 0.0).astype(float)
            outage_ref = (R_v_ref <= 0.0).astype(float)
            shortfall = np.maximum(cfg.min_quality_threshold - Q_tk, 0.0)
            shortfall_ref = np.maximum(cfg.min_quality_threshold - Q_tk_ref, 0.0)
            ep_outages.append(float(np.mean(outage_k)))
            ep_shortfalls.append(float(np.mean(shortfall)))
            jfi = jain_fairness_index(Q_tk)
            jfi_ref = jain_fairness_index(Q_tk_ref)
            r_vec = (
                ((Q_t - Q_t_ref) / K) * 2.0
                + cfg.ppo_fairness_bonus * (jfi - jfi_ref)
                - 0.20 * agent.lambda_outage * (outage_k - outage_ref)
                - 0.20 * agent.lambda_quality * (shortfall - shortfall_ref)
            )
            ep_reward += float(np.mean(r_vec))
            trajectory.append(
                {
                    "state": state_t,
                    "action": raw_act,
                    "log_prob": log_p,
                    "value": val,
                    "reward": r_vec,
                }
            )

        r_bar_end = np.maximum(np.mean(R_v_hist[max(0, T - cfg.window_size_t0) :], axis=0), cfg.rbar_floor)
        state_end = agent.build_uav_state(
            ep, T - 1, pred_cqi[T - 1], r_bar_end, last_rb_share, N,
            obs_mean_t=obs_m_all[T - 1], obs_mean_prev=obs_m_all[T - 2] if T > 1 else None,
        )
        _, _, _, last_val = agent.act(state_end, deterministic=True)
        p_loss, v_loss = agent.update(trajectory, last_val=last_val)
        # C4: online dual ascent on outage and minimum-quality multipliers
        mean_ep_outage = float(np.mean(ep_outages))
        mean_shortfall = float(np.mean(ep_shortfalls)) if ep_shortfalls else 0.0
        agent.lambda_outage = float(
            np.clip(agent.lambda_outage + cfg.lagrangian_lr * (mean_ep_outage - cfg.outage_target), 0.05, 4.0)
        )
        agent.lambda_quality = float(np.clip(agent.lambda_quality + cfg.lagrangian_lr * mean_shortfall, 0.0, 4.0))

        alpha_arr = np.asarray(ep_alphas)
        records.append(
            {
                "episode": ep_idx,
                "ppo_reward": ep_reward,
                "ppo_policy_loss": p_loss,
                "ppo_value_loss": v_loss,
                "ppo_mean_alpha": float(np.mean(alpha_arr)),
                "ppo_alpha_close": float(np.mean(alpha_arr[:, : max(1, K // 4)])),
                "ppo_alpha_edge": float(np.mean(alpha_arr[:, -max(1, K // 4) :])),
                "lambda_outage": agent.lambda_outage,
                "lambda_quality": agent.lambda_quality,
            }
        )

    history_df = pd.DataFrame(records)
    history_df["ppo_reward_ma"] = history_df["ppo_reward"].rolling(8, min_periods=1).mean()
    return agent, history_df
