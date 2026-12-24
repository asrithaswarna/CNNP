"""Contribution C1 + C2 + C4: Per-UAV Attention/MLP PPO Agent."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from uav_opt.agents.predictor import (
    calibrate_episode_forecasts,
    effective_cqi_forecast,
    predict_cqi_sequence,
    predict_cqi_with_uncertainty,
)
from uav_opt.channel_a2g import ChannelEpisode, LAWNChannelSimulator
from uav_opt.config import SimConfig, set_global_seed
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import OLLAController
from uav_opt.metrics import jain_fairness_index
from uav_opt.video import compute_video_quality, content_priority_multiplier


# Per-UAV state layout: CQI, trend, predicted CQI, R_bar, RB share,
# distance, elevation, theta, beta, total RBs. Shared by PPO, SAC, TD3, and DDPG.
STATE_FEAT_DIM = 10
# Optional C1 features (cfg.ppo_rich_state): gap to the next bitrate level, RBs needed to reach it, recent outage,
# wasted capacity, marginal quality gain of that level, quality shortfall.
RICH_EXTRA_DIM = 6

# Domain randomization grid shared by every learner (PPO, SAC, TD3, DDPG).
DR_K_CHOICES = (8, 12, 16, 20)
DR_N_CHOICES = (25, 36, 52, 79)


def state_feat_dim(cfg: SimConfig) -> int:
    """Per-UAV state width for the configured feature set."""
    return STATE_FEAT_DIM + (RICH_EXTRA_DIM if cfg.ppo_rich_state else 0)


def visible_profiles(ep: ChannelEpisode, t: int, cfg: SimConfig) -> Tuple[np.ndarray, np.ndarray]:
    """(theta, beta) the scheduler may use at TTI t. Quality is always scored with `ep.true_profiles()` (C4)."""
    return ep.visible_profiles(t, cfg.content_aware, cfg.theta_base, cfg.beta_base, cfg.content_report_delay_ttis)


def learned_priority_weights(
    r_bar: np.ndarray, alphas: np.ndarray, priority: np.ndarray,
    theta: np.ndarray, beta: np.ndarray, cfg: SimConfig,
) -> np.ndarray:
    """Combine learned priorities with the visible content quality deficit."""
    gain = cfg.quality_priority_gain if cfg.content_aware else 0.0
    content = content_priority_multiplier(
        r_bar, theta, beta, cfg.theta_base, cfg.min_quality_threshold, gain,
        mission_priority=cfg.content_mission_priority and cfg.content_aware,
        mission_weights=(cfg.mission_weight_low, cfg.mission_weight_med, cfg.mission_weight_high),
    )
    # Center the rate before applying per-UAV exponent adjustments. This keeps
    # relative priorities unchanged if the rate unit is changed. Scalar alpha
    # retains the same ordering as the original power-law rule.
    rate = np.maximum(np.asarray(r_bar, dtype=float), 1e-9)
    center = float(np.exp(np.mean(np.log(rate))))
    return (1.0 / rate) * np.exp(-(alphas - 1.0) * np.log(rate / center)) * priority * content


class RichStateTracker:
    """Per-UAV features built only from information available at the start of TTI t (previous-TTI outcomes)."""

    def __init__(self, cfg: SimConfig, K: int, N: int, bitrates: np.ndarray) -> None:
        self.cfg = cfg
        self.K, self.N = K, N
        self.bt = np.asarray(bitrates, dtype=float)
        self.step = float(self.bt[0])
        self.out_ema = np.zeros(K)
        self.R_mcs = np.zeros(K)
        self.R_v = np.zeros(K)
        self.rbs = np.zeros(K)
        self.Q = np.zeros(K)
        self.have_prev = False

    def update(self, R_mcs: np.ndarray, R_v: np.ndarray, x_tk: np.ndarray, Q_tk: np.ndarray) -> None:
        self.out_ema = 0.8 * self.out_ema + 0.2 * (np.asarray(R_v) <= 0.0)
        self.R_mcs = np.asarray(R_mcs, dtype=float).copy()
        self.R_v = np.asarray(R_v, dtype=float).copy()
        self.rbs = np.sum(x_tk, axis=1).astype(float)
        self.Q = np.asarray(Q_tk, dtype=float).copy()
        self.have_prev = True

    def features(self, theta_vis: np.ndarray, r_bar_prev: np.ndarray) -> np.ndarray:
        K, W = self.K, self.cfg.window_size_t0
        f = np.zeros((K, RICH_EXTRA_DIM), dtype=np.float32)
        if not self.have_prev:
            f[:, 0] = 1.0
            return f
        idx = np.searchsorted(self.bt, self.R_mcs + 1e-9, side="right")
        nxt = np.where(idx < len(self.bt), self.bt[np.minimum(idx, len(self.bt) - 1)], self.R_mcs)
        gap = np.maximum(nxt - self.R_mcs, 0.0)
        per_rb = np.where(self.rbs > 0, self.R_mcs / np.maximum(self.rbs, 1.0), 0.0)
        per_rb = np.maximum(per_rb, 0.2 * self.cfg.rb_bandwidth_mhz * 2.0)
        fair_share = max(self.N / K, 1.0)
        f[:, 0] = np.clip(gap / self.step, 0.0, 1.0)                                   # distance to next level
        f[:, 1] = np.clip(gap / per_rb / fair_share, 0.0, 2.0) * 0.5                    # RBs needed (vs fair share)
        f[:, 2] = self.out_ema                                                          # recent outage
        f[:, 3] = np.clip((self.R_mcs - self.R_v) / np.maximum(self.R_mcs, self.step), 0.0, 1.0)  # wasted capacity
        rb = np.maximum(r_bar_prev, self.cfg.rbar_floor)
        f[:, 4] = np.clip(theta_vis * np.log10(1.0 + (nxt - self.R_v) / (W * rb)) * 30.0, 0.0, 2.0)  # marginal gain
        f[:, 5] = np.clip(np.maximum(self.cfg.min_quality_threshold - self.Q, 0.0) / max(self.cfg.min_quality_threshold, 1e-6), 0.0, 1.0)
        return f


class PFRepairReference:
    """Static-alpha reference scheduler (PF, alpha = 1, same inner layer) used in the reward.

    Every learner is rewarded for its gain over this reference (base paper Eq. 24, Q_t - Q_t^o), which
    makes the reward comparable across random (K, N). It keeps its own OLLA state and R_v history.
    """

    def __init__(self, cfg: SimConfig, K: int, T: int) -> None:
        self.cfg = cfg
        self.hist = np.zeros((T, K), dtype=float)
        self.olla = (
            OLLAController(K, target_bler=cfg.olla_target_bler, step_up=cfg.olla_step_up)
            if cfg.olla_enabled
            else None
        )

    def step(
        self,
        ep: ChannelEpisode,
        t: int,
        bitrates: np.ndarray,
        pred_in: Optional[np.ndarray],
        obs_mean_raw: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        cfg = self.cfg
        K = self.hist.shape[1]
        N = ep.cqi_obs.shape[2]
        st = max(0, t - cfg.window_size_t0)
        r_bar = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(np.mean(self.hist[st:t], axis=0), cfg.rbar_floor)
        th_v, bt_v = visible_profiles(ep, t, cfg)
        if self.cfg.ppo_ref_mode == "rr":
            rr_owner = (t * N + np.arange(N)) % K
            w_ref = np.ones(K, dtype=float)
        else:
            rr_owner = None
            w_ref = (r_bar ** (-1.0)) * (th_v / cfg.theta_base)
        x_ref, _, _, R_v_ref, bler_ref = inner_layer_bitrate_aware(
            ep.cqi_obs[t], w_ref, ep.distances_2d[t], th_v, bt_v, self.hist, t, bitrates,
            rb_bandwidth_mhz=cfg.rb_bandwidth_mhz, window_size=cfg.window_size_t0,
            var_penalty=cfg.var_penalty, distance_boost=cfg.distance_boost,
            pred_cqi_mean=pred_in, cqi_true_t=ep.cqi_true[t], enable_repair=cfg.enable_repair,
            seed_rr_frac=cfg.rr_seed_frac, rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
            obs_mean_cqi=obs_mean_raw, bler_steepness=cfg.bler_steepness,
            uplink_power_cap=cfg.uplink_power_cap, power_ref_rbs=cfg.power_ref_rbs,
            eesm_mcs=cfg.eesm_mcs, eesm_beta=cfg.eesm_beta,
            olla_offsets=self.olla.offsets if self.olla is not None else None, rbg_size=cfg.rbg_size,
            init_owner=rr_owner,
        )
        if self.olla is not None:
            self.olla.update(bler_ref, np.sum(x_ref, axis=1) > 0, rng=rng)
        self.hist[t] = R_v_ref
        return R_v_ref


def shaped_reward(
    cfg: SimConfig,
    Q_tk: np.ndarray,
    Q_tk_ref: np.ndarray,
    R_v: np.ndarray,
    R_v_ref: np.ndarray,
    lambda_outage: float,
    lambda_quality: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-UAV reward shared by all learners: quality gain + fairness gain - penalised outage/shortfall.

    Returns (reward_vector, outage_indicator, quality_shortfall) for the learner's own scheduler.

    Credit assignment (`cfg.ppo_credit`): "fleet" gives every UAV the same fleet-mean quality gain, so the per-UAV
    advantages differ only through the outage/shortfall terms and a per-UAV policy has almost no signal to
    separate UAVs. "own" credits each UAV with its own quality gain (the sum over UAVs is unchanged); "mixed"
    is the average of both.
    """
    K = len(Q_tk)
    outage_k = (R_v <= 0.0).astype(float)
    outage_ref = (R_v_ref <= 0.0).astype(float)
    shortfall = np.maximum(cfg.min_quality_threshold - Q_tk, 0.0)
    shortfall_ref = np.maximum(cfg.min_quality_threshold - Q_tk_ref, 0.0)
    fleet_gain = ((float(np.sum(Q_tk)) - float(np.sum(Q_tk_ref))) / K) * 2.0
    own_gain = (np.asarray(Q_tk) - np.asarray(Q_tk_ref)) * 2.0
    if cfg.ppo_credit == "own":
        q_term = own_gain
    elif cfg.ppo_credit == "mixed":
        q_term = 0.5 * own_gain + 0.5 * fleet_gain
    else:
        q_term = fleet_gain
    r_vec = (
        q_term
        + cfg.ppo_fairness_bonus * (jain_fairness_index(Q_tk) - jain_fairness_index(Q_tk_ref))
        - 0.20 * lambda_outage * (outage_k - outage_ref)
        - 0.20 * lambda_quality * (shortfall - shortfall_ref)
    )
    return r_vec, outage_k, shortfall


def lyapunov_priority_weights(
    r_bar_prev: np.ndarray,
    theta_vis: np.ndarray,
    z_out: np.ndarray,
    aoi: np.ndarray,
    cfg: SimConfig,
    use_content: bool = True,
) -> np.ndarray:
    """Analytical Marginal-Utility + Lyapunov Virtual-Queue + AoI priority weights (C1, ~0.005 ms/TTI).

    Combines exact log-utility gradient (theta_k / R_bar_k) with Lyapunov drift-plus-penalty
    weights for per-UAV outage debt `z_out` and Age-of-Information `aoi`.
    """
    w = r_bar_prev ** (-1.0)
    if use_content:
        w = w * (theta_vis / cfg.theta_base)
    if cfg.lyap_outage_weight > 0.0 or cfg.lyap_aoi_weight > 0.0:
        w = w * (1.0 + cfg.lyap_outage_weight * z_out + cfg.lyap_aoi_weight * aoi)
    return w


def update_duals(
    cfg: SimConfig,
    lambda_outage: float,
    lambda_quality: float,
    mean_outage: float,
    mean_shortfall: float,
    ref_outage: float = 0.0,
) -> Tuple[float, float]:
    """Projected dual ascent. Both multipliers rise above their target and fall below it.

    The outage target is max(cfg.outage_target, ref_outage): a target below what the static-alpha
    reference itself achieves is infeasible, and the multiplier would grow without bound and trade
    video quality for outage the scheduler cannot remove (observed: quality 38.8 vs 40.4).
    """
    target = max(cfg.outage_target, ref_outage)
    lam_o = float(np.clip(lambda_outage + cfg.lagrangian_lr * (mean_outage - target), 0.05, 4.0))
    lam_q = float(np.clip(lambda_quality + cfg.lagrangian_lr * (mean_shortfall - cfg.shortfall_target), 0.0, 4.0))
    return lam_o, lam_q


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
        priority_gain: float = 0.0,
    ) -> None:
        super().__init__()
        self.alpha_max = alpha_max
        self.use_attention = use_attention
        self.scalar_alpha = scalar_alpha
        self.priority_gain = float(priority_gain) if not scalar_alpha else 0.0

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
            nn.Linear(32, 2 if self.priority_gain > 0.0 else 1),
        )
        # State- and UAV-dependent exploration std (a single shared parameter cannot differentiate UAVs)
        self.log_std_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 2 if self.priority_gain > 0.0 else 1),
        )
        nn.init.zeros_(self.log_std_head[-1].weight)
        nn.init.constant_(self.log_std_head[-1].bias, -1.6)
        # Begin at proportional fairness and learn bounded deviations from it.
        nn.init.zeros_(self.actor_head[-1].weight)
        nn.init.zeros_(self.actor_head[-1].bias)
        if self.priority_gain > 0.0:
            nn.init.zeros_(self.actor_head[-1].weight[1])
            nn.init.zeros_(self.actor_head[-1].bias[1])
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
        feat = torch.cat([h, ctx], dim=-1)
        raw_mu = self.actor_head(feat)
        raw_log_std = self.log_std_head(feat)
        if self.priority_gain > 0.0 and not self.scalar_alpha:
            # Start from a bounded fairness prior. The actor learns corrections
            # to the prior, and the same transformation is used in PPO updates.
            rate = torch.clamp(state[..., 3], min=1e-4)
            log_rate = torch.log(rate)
            prior = 0.5 * torch.tanh(log_rate.mean(dim=1, keepdim=True) - log_rate)
            raw_mu = torch.stack((raw_mu[..., 0] + prior, raw_mu[..., 1]), dim=-1)
        if self.priority_gain <= 0.0:
            raw_mu = raw_mu.squeeze(-1)
            raw_log_std = raw_log_std.squeeze(-1)
        if self.scalar_alpha:
            raw_mu = raw_mu.mean(dim=1, keepdim=True).expand_as(raw_mu)
            raw_log_std = raw_log_std.mean(dim=1, keepdim=True).expand_as(raw_log_std)
        std = torch.exp(torch.clamp(raw_log_std, -2.0, 0.3))
        value = self.critic_head(z).squeeze(-1)
        return raw_mu, std, value


class AttentionPPOAgent:
    """PPO-Clip Agent outputting continuous per-UAV (or scalar) priority exponents alpha_{t,k}."""

    def __init__(self, cfg: SimConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.rich_state = bool(cfg.ppo_rich_state)
        self.net = AttentionActorCritic(
            feat_dim=state_feat_dim(cfg),
            embed_dim=cfg.ppo_embed_dim,
            num_heads=cfg.ppo_num_heads,
            alpha_max=cfg.ppo_alpha_max,
            use_attention=cfg.use_attention,
            scalar_alpha=cfg.ppo_scalar_alpha,
            priority_gain=cfg.ppo_priority_gain,
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.ppo_lr)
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
        theta_vis: Optional[np.ndarray] = None,
        beta_vis: Optional[np.ndarray] = None,
        extra: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Construct the (K, 10) permutation-invariant per-UAV state matrix (K, 16 with `extra`).

        Columns are mean CQI, CQI trend, predicted CQI, recent bitrate, last RB share,
        distance, elevation, scheduler-visible theta, scheduler-visible beta, and total RB count,
        followed by the optional rich features from `RichStateTracker`.
        """
        K = ep.cqi_obs.shape[1]
        theta_vis = ep.theta_k if theta_vis is None else theta_vis
        beta_vis = ep.beta_k if beta_vis is None else beta_vis
        obs_cqi = (np.mean(ep.cqi_obs[t], axis=1) / 15.0) if obs_mean_t is None else obs_mean_t
        state = np.empty((K, STATE_FEAT_DIM + (0 if extra is None else extra.shape[1])), dtype=np.float32)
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
        state[:, 7] = theta_vis * (1.0 / 1.2)
        state[:, 8] = beta_vis * (1.0 / 200.0)
        state[:, 9] = N / 106.0
        if extra is not None:
            state[:, STATE_FEAT_DIM:] = extra
        return state

    def act_with_priority(
        self, state_np: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample (or evaluate mean) per-UAV alpha_{t,k} and optional bounded priority multiplier exp(beta_{t,k})."""
        s_t = torch.from_numpy(state_np).unsqueeze(0)
        if self.net.training:
            self.net.eval()
        pgain = self.net.priority_gain
        with torch.inference_mode():
            raw_mu, std, val = self.net(s_t)
            if deterministic:
                if pgain > 0.0:
                    alphas = (self.cfg.ppo_alpha_max * torch.sigmoid(raw_mu[..., 0])).squeeze(0).numpy()
                    betas = (pgain * torch.tanh(raw_mu[..., 1])).squeeze(0).numpy()
                    prio = np.exp(betas)
                else:
                    alphas = (self.cfg.ppo_alpha_max * torch.sigmoid(raw_mu)).squeeze(0).numpy()
                    prio = np.ones_like(alphas)
                retention = float(getattr(self.cfg, "ppo_per_uav_retention", 1.0))
                if not 0.0 <= retention <= 1.0:
                    raise ValueError("ppo_per_uav_retention must be in [0, 1]")
                if retention != 1.0:
                    alphas = alphas.mean() + retention * (alphas - alphas.mean())
                    prio = np.maximum(prio, 1e-8) ** retention
                zeros = np.zeros_like(alphas)
                return alphas, prio, raw_mu.squeeze(0).numpy(), zeros, val.squeeze(0).numpy()
            dist = torch.distributions.Normal(raw_mu, std)
            z_sample = dist.sample()
            lp = dist.log_prob(z_sample)
            if pgain > 0.0:
                lp = lp.sum(dim=-1)
                alphas = (self.cfg.ppo_alpha_max * torch.sigmoid(z_sample[..., 0])).squeeze(0).numpy()
                betas = (pgain * torch.tanh(z_sample[..., 1])).squeeze(0).numpy()
                prio = np.exp(betas)
            else:
                alphas = (self.cfg.ppo_alpha_max * torch.sigmoid(z_sample)).squeeze(0).numpy()
                prio = np.ones_like(alphas)
        return alphas, prio, z_sample.squeeze(0).numpy(), lp.squeeze(0).numpy(), val.squeeze(0).numpy()

    def act(self, state_np: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample (or evaluate mean) per-UAV continuous priority exponents alpha_{t,k}."""
        alphas, _, raw_act, log_prob, val = self.act_with_priority(state_np, deterministic=deterministic)
        return alphas, raw_act, log_prob, val

    def update(self, trajectory: List[Dict[str, Any]], last_val: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """Run per-UAV PPO-Clip policy and value updates with vectorized GAE."""
        rewards = np.asarray([step["reward"] for step in trajectory], dtype=np.float32)
        values = np.asarray([step["value"] for step in trajectory], dtype=np.float32)
        T_ep, K = rewards.shape
        advantages = np.zeros((T_ep, K), dtype=np.float32)
        gae = np.zeros(K, dtype=np.float32)
        v_boot = np.zeros(K, dtype=np.float32) if last_val is None else last_val.astype(np.float32)
        for i in reversed(range(T_ep)):
            duration = int(trajectory[i].get("duration", 1))
            discount = self.cfg.ppo_gamma ** duration
            next_v = values[i + 1] if i + 1 < T_ep else v_boot
            delta = rewards[i] + discount * next_v - values[i]
            gae = delta + discount * self.cfg.ppo_gae_lambda * gae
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
            if self.net.priority_gain > 0.0:
                new_lp = dist.log_prob(actions_t).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
            else:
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

    records: List[Dict[str, float]] = []

    for ep_idx in range(1, cfg.ppo_episodes + 1):
        k_dr = int(rng.choice(DR_K_CHOICES))
        n_dr = int(rng.choice(DR_N_CHOICES))
        ep = sim.generate(K=k_dr, N=n_dr, T=cfg.ppo_episode_steps, seed=seed + 5000 + ep_idx)
        if predictor is not None and cfg.use_predictor:
            _pred_h, _pred_u = predict_cqi_with_uncertainty(predictor, ep, cfg.lstm_history)
            pred_cqi, pred_std = effective_cqi_forecast(_pred_h, _pred_u, cfg.predictor_multistep_blend)
            if cfg.conformal_enabled:
                pred_std, _, _, _ = calibrate_episode_forecasts(pred_cqi, pred_std, ep, cfg)
        else:
            pred_cqi = np.mean(ep.cqi_obs, axis=2)
            pred_std = None
        obs_m_all = np.mean(ep.cqi_obs, axis=2) / 15.0

        T, K, N = ep.cqi_obs.shape
        R_v_hist = np.zeros((T, K), dtype=float)
        ref = PFRepairReference(cfg, K, T)
        last_rb_share = np.full(K, 1.0 / K, dtype=float)
        olla = (
            OLLAController(K, target_bler=cfg.olla_target_bler, step_up=cfg.olla_step_up)
            if cfg.olla_enabled
            else None
        )

        rich = RichStateTracker(cfg, K, N, bitrates) if cfg.ppo_rich_state else None
        outer_L = max(1, int(cfg.outer_interval))
        cached_alphas = np.ones(K, dtype=float)
        cached_prio = np.ones(K, dtype=float)
        trajectory: List[Dict[str, Any]] = []
        ep_reward = 0.0
        ep_alphas = []
        ep_outages = []
        ep_ref_outages = []
        ep_shortfalls = []

        for t in range(T):
            st = max(0, t - cfg.window_size_t0)
            r_bar_prev = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(np.mean(R_v_hist[st:t], axis=0), cfg.rbar_floor)
            pred_in = pred_cqi[t] if (predictor is not None and cfg.use_predictor and cfg.predictor_in_weights) else None
            pred_std_in = pred_std[t] if (pred_std is not None and cfg.use_predictor and cfg.predictor_in_weights) else None
            th_v, bt_v = visible_profiles(ep, t, cfg)
            th_true, bt_true = ep.true_at(t)
            is_outer = (t % outer_L == 0)
            if is_outer:
                state_t = agent.build_uav_state(
                    ep, t, pred_cqi[t], r_bar_prev, last_rb_share, N,
                    obs_mean_t=obs_m_all[t], obs_mean_prev=obs_m_all[t - 1] if t > 0 else None,
                    theta_vis=th_v, beta_vis=bt_v,
                    extra=rich.features(th_v, r_bar_prev) if rich is not None else None,
                )
                cached_alphas, cached_prio, raw_act, log_p, val = agent.act_with_priority(state_t, deterministic=False)
            alphas, prio_mult = cached_alphas, cached_prio
            ep_alphas.append(alphas)

            weights = learned_priority_weights(r_bar_prev, alphas, prio_mult, th_v, bt_v, cfg)
            x_tk, _, R_mcs_t, R_v, bler = inner_layer_bitrate_aware(
                ep.cqi_obs[t],
                weights,
                ep.distances_2d[t],
                th_v,
                bt_v,
                R_v_hist,
                t,
                bitrates,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0,
                var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_in,
                pred_cqi_std=pred_std_in,
                pred_uncertainty_k=cfg.predictor_uncertainty_k,
                pred_up_gain=cfg.predictor_up_gain,
                pred_down_gain=cfg.predictor_down_gain,
                content_marginal_c3=cfg.content_marginal_c3,
                min_quality_threshold=cfg.min_quality_threshold,
                cqi_true_t=ep.cqi_true[t],
                enable_repair=cfg.enable_repair,
                seed_rr_frac=cfg.rr_seed_frac,
                rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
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

            # Static-alpha reference (shared by every learner) makes the reward invariant to random (K, N)
            R_v_ref = ref.step(ep, t, bitrates, pred_in, obs_m_all[t] * 15.0, rng)

            R_v_hist[t] = R_v
            last_rb_share = np.sum(x_tk, axis=1) / float(N)
            Q_tk, _, _ = compute_video_quality(R_v_hist, t, cfg.window_size_t0, th_true, bt_true)
            Q_tk_ref, _, _ = compute_video_quality(ref.hist, t, cfg.window_size_t0, th_true, bt_true)
            if rich is not None:
                rich.update(R_mcs_t, R_v, x_tk, Q_tk)

            r_vec, outage_k, shortfall = shaped_reward(
                cfg, Q_tk, Q_tk_ref, R_v, R_v_ref, agent.lambda_outage, agent.lambda_quality
            )
            ep_outages.append(float(np.mean(outage_k)))
            ep_ref_outages.append(float(np.mean(R_v_ref <= 0.0)))
            ep_shortfalls.append(float(np.mean(shortfall)))
            ep_reward += float(np.mean(r_vec))
            if is_outer:
                trajectory.append(
                    {
                        "state": state_t,
                        "action": raw_act,
                        "log_prob": log_p,
                        "value": val,
                        "reward": r_vec.copy(),
                        "duration": 1,
                    }
                )
            elif trajectory:
                duration = trajectory[-1]["duration"]
                trajectory[-1]["reward"] += (cfg.ppo_gamma ** duration) * r_vec
                trajectory[-1]["duration"] = duration + 1

        # Each generated episode is terminal. Do not bootstrap from its last state.
        p_loss, v_loss = agent.update(trajectory)
        # C4: projected dual ascent on the outage and minimum-quality multipliers (up above target, down below)
        mean_ep_outage = float(np.mean(ep_outages))
        mean_shortfall = float(np.mean(ep_shortfalls)) if ep_shortfalls else 0.0
        agent.lambda_outage, agent.lambda_quality = update_duals(
            cfg, agent.lambda_outage, agent.lambda_quality, mean_ep_outage, mean_shortfall,
            ref_outage=float(np.mean(ep_ref_outages)),
        )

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
                "ppo_outage": mean_ep_outage,
                "lambda_outage": agent.lambda_outage,
                "lambda_quality": agent.lambda_quality,
            }
        )

    history_df = pd.DataFrame(records)
    history_df["ppo_reward_ma"] = history_df["ppo_reward"].rolling(8, min_periods=1).mean()
    return agent, history_df
