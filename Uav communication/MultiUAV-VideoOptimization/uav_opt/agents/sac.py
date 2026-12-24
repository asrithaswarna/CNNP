"""C1 Off-Policy Continuous-Alpha Agents: SAC, TD3 & DDPG (per-UAV, permutation-invariant).

All three learners use the same state, reward (`shaped_reward`), static-alpha reference
(`PFRepairReference`), dual-ascent update (`update_duals`) and (K, N) domain randomization as the PPO agent,
so the comparison between learners differs only in the algorithm.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from uav_opt.agents.ppo import (
    DR_K_CHOICES,
    DR_N_CHOICES,
    STATE_FEAT_DIM,
    AttentionPPOAgent,
    PFRepairReference,
    RichStateTracker,
    learned_priority_weights,
    shaped_reward,
    state_feat_dim,
    update_duals,
    visible_profiles,
)
from uav_opt.agents.predictor import (
    calibrate_episode_forecasts,
    effective_cqi_forecast,
    predict_cqi_with_uncertainty,
)
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig, set_global_seed
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import OLLAController
from uav_opt.video import compute_video_quality

_Transition = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]


class PerUAVActor(nn.Module):
    """Permutation-invariant per-UAV continuous actor outputting alpha in [0, alpha_max]."""

    def __init__(self, feat_dim: int = STATE_FEAT_DIM, hidden_dim: int = 64, alpha_max: float = 2.0, stochastic: bool = True) -> None:
        super().__init__()
        self.alpha_max = alpha_max
        self.stochastic = stochastic
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.log_std_head = nn.Linear(hidden_dim, 1) if stochastic else None

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # state: (..., K, feat_dim)
        h = self.net(state)
        mu = self.mu_head(h).squeeze(-1)
        if not self.stochastic or self.log_std_head is None:
            return self.alpha_max * torch.sigmoid(mu), None
        log_std = torch.clamp(self.log_std_head(h).squeeze(-1), -4.0, 0.5)
        return mu, log_std

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(state)
        assert log_std is not None
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        sig = torch.sigmoid(z)
        alpha = self.alpha_max * sig
        log_prob = dist.log_prob(z) - torch.log(self.alpha_max * sig * (1.0 - sig) + 1e-6)
        return alpha, log_prob


class TwinQCritic(nn.Module):
    """Twin Q-networks for per-UAV (state, alpha) evaluation."""

    def __init__(self, feat_dim: int = STATE_FEAT_DIM, hidden_dim: int = 64) -> None:
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(feat_dim + 1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.q2 = nn.Sequential(nn.Linear(feat_dim + 1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([state, action.unsqueeze(-1)], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class _OffPolicyBase:
    """Shared replay buffer, dual multipliers and act() interface for SAC, TD3 and DDPG.

    Fleet size K varies across domain-randomized episodes, so transitions are stored per K and a
    minibatch is drawn from a single K bucket (chosen proportionally to bucket size).
    """

    def __init__(self, cfg: SimConfig, seed: int = 42, stochastic: bool = True) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        fdim = state_feat_dim(cfg)
        self.actor = PerUAVActor(fdim, 64, cfg.ppo_alpha_max, stochastic=stochastic)
        self.critic = TwinQCritic(fdim, 64)
        self.critic_target = TwinQCritic(fdim, 64)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        self.replay: Dict[int, Deque[_Transition]] = {}
        self.max_replay_per_k = 5_000
        self.batch_size = 64
        self.gamma = cfg.ppo_gamma
        self.tau = 0.01
        self.lambda_outage = float(cfg.ppo_outage_penalty)
        self.lambda_quality = 0.0

    def store(self, s: np.ndarray, a: np.ndarray, r: np.ndarray, sn: np.ndarray, done: bool) -> None:
        bucket = self.replay.setdefault(int(s.shape[0]), deque(maxlen=self.max_replay_per_k))
        bucket.append((s, a, r, sn, float(done)))

    def _sample(self) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Draw one minibatch from a single K bucket; None until enough transitions exist."""
        sizes = {k: len(b) for k, b in self.replay.items() if len(b) >= self.batch_size}
        if not sizes:
            return None
        ks = list(sizes)
        probs = np.asarray([sizes[k] for k in ks], dtype=float)
        k_pick = int(self.rng.choice(ks, p=probs / probs.sum()))
        bucket = self.replay[k_pick]
        idx = self.rng.integers(0, len(bucket), size=self.batch_size)
        batch = [bucket[i] for i in idx]
        s = torch.from_numpy(np.asarray([b[0] for b in batch], dtype=np.float32))
        a = torch.from_numpy(np.asarray([b[1] for b in batch], dtype=np.float32))
        r = torch.from_numpy(np.asarray([b[2] for b in batch], dtype=np.float32))
        sn = torch.from_numpy(np.asarray([b[3] for b in batch], dtype=np.float32))
        d = torch.tensor([b[4] for b in batch], dtype=torch.float32).unsqueeze(-1)
        return s, a, r, sn, d

    def _soft_update(self, src: nn.Module, dst: nn.Module) -> None:
        for p, tp in zip(src.parameters(), dst.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)


class SACAgent(_OffPolicyBase):
    """Soft Actor-Critic (SAC) per-UAV continuous-alpha agent (C1)."""

    def __init__(self, cfg: SimConfig, seed: int = 42, entropy_alpha: float = 0.05) -> None:
        super().__init__(cfg, seed=seed, stochastic=True)
        self.entropy_alpha = entropy_alpha

    def act(self, state_np: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_t = torch.from_numpy(state_np).unsqueeze(0)
        with torch.inference_mode():
            if deterministic:
                mu, _ = self.actor(s_t)
                alphas = (self.cfg.ppo_alpha_max * torch.sigmoid(mu)).squeeze(0).numpy()
            else:
                alpha_t, _ = self.actor.sample(s_t)
                alphas = alpha_t.squeeze(0).numpy()
        zeros = np.zeros_like(alphas)
        return alphas, alphas, zeros, zeros

    def update_step(self) -> Optional[float]:
        batch = self._sample()
        if batch is None:
            return None
        s, a, r, sn, d = batch

        with torch.no_grad():
            an, log_pn = self.actor.sample(sn)
            q1n, q2n = self.critic_target(sn, an)
            qn = torch.min(q1n, q2n) - self.entropy_alpha * log_pn
            q_targ = r + self.gamma * (1.0 - d) * qn

        q1, q2 = self.critic(s, a)
        c_loss = nn.functional.mse_loss(q1, q_targ) + nn.functional.mse_loss(q2, q_targ)
        self.critic_opt.zero_grad()
        c_loss.backward()
        self.critic_opt.step()

        a_pi, log_p = self.actor.sample(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        a_loss = (self.entropy_alpha * log_p - torch.min(q1_pi, q2_pi)).mean()
        self.actor_opt.zero_grad()
        a_loss.backward()
        self.actor_opt.step()

        self._soft_update(self.critic, self.critic_target)
        return float(c_loss.item())


class TD3Agent(_OffPolicyBase):
    """Twin Delayed DDPG (TD3) per-UAV continuous-alpha agent (C1)."""

    def __init__(self, cfg: SimConfig, seed: int = 42, policy_noise: float = 0.15) -> None:
        super().__init__(cfg, seed=seed, stochastic=False)
        self.actor_target = PerUAVActor(state_feat_dim(cfg), 64, cfg.ppo_alpha_max, stochastic=False)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.policy_noise = policy_noise
        self.step_count = 0

    def act(self, state_np: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_t = torch.from_numpy(state_np).unsqueeze(0)
        with torch.inference_mode():
            alphas, _ = self.actor(s_t)
            a_np = alphas.squeeze(0).numpy()
        if not deterministic:
            a_np = np.clip(a_np + self.rng.normal(0.0, self.policy_noise, size=a_np.shape), 0.0, self.cfg.ppo_alpha_max).astype(np.float32)
        zeros = np.zeros_like(a_np)
        return a_np, a_np, zeros, zeros

    def update_step(self) -> Optional[float]:
        batch = self._sample()
        if batch is None:
            return None
        s, a, r, sn, d = batch
        self.step_count += 1

        with torch.no_grad():
            an, _ = self.actor_target(sn)
            noise = torch.clamp(torch.randn_like(an) * self.policy_noise, -0.3, 0.3)
            an = torch.clamp(an + noise, 0.0, self.cfg.ppo_alpha_max)
            q1n, q2n = self.critic_target(sn, an)
            q_targ = r + self.gamma * (1.0 - d) * torch.min(q1n, q2n)

        q1, q2 = self.critic(s, a)
        c_loss = nn.functional.mse_loss(q1, q_targ) + nn.functional.mse_loss(q2, q_targ)
        self.critic_opt.zero_grad()
        c_loss.backward()
        self.critic_opt.step()

        if self.step_count % 2 == 0:
            a_pi, _ = self.actor(s)
            q1_pi, _ = self.critic(s, a_pi)
            a_loss = -q1_pi.mean()
            self.actor_opt.zero_grad()
            a_loss.backward()
            self.actor_opt.step()
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)
        return float(c_loss.item())


class DDPGAgent(_OffPolicyBase):
    """Deep Deterministic Policy Gradient (DDPG) per-UAV continuous-alpha agent."""

    def __init__(self, cfg: SimConfig, seed: int = 42, noise_std: float = 0.15) -> None:
        super().__init__(cfg, seed=seed, stochastic=False)
        self.actor_target = PerUAVActor(state_feat_dim(cfg), 64, cfg.ppo_alpha_max, stochastic=False)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.noise_std = noise_std

    def act(self, state_np: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_t = torch.from_numpy(state_np).unsqueeze(0)
        with torch.inference_mode():
            alphas, _ = self.actor(s_t)
            a_np = alphas.squeeze(0).numpy()
        if not deterministic:
            a_np = np.clip(a_np + self.rng.normal(0.0, self.noise_std, size=a_np.shape), 0.0, self.cfg.ppo_alpha_max).astype(np.float32)
        zeros = np.zeros_like(a_np)
        return a_np, a_np, zeros, zeros

    def update_step(self) -> Optional[float]:
        batch = self._sample()
        if batch is None:
            return None
        s, a, r, sn, d = batch

        with torch.no_grad():
            an, _ = self.actor_target(sn)
            qn, _ = self.critic_target(sn, an)
            q_targ = r + self.gamma * (1.0 - d) * qn

        q1, _ = self.critic(s, a)
        c_loss = nn.functional.mse_loss(q1, q_targ)
        self.critic_opt.zero_grad()
        c_loss.backward()
        self.critic_opt.step()

        a_pi, _ = self.actor(s)
        q1_pi, _ = self.critic(s, a_pi)
        a_loss = -q1_pi.mean()
        self.actor_opt.zero_grad()
        a_loss.backward()
        self.actor_opt.step()
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)
        return float(c_loss.item())


def train_offpolicy_agent(
    cfg: SimConfig,
    algo: str = "sac",
    predictor: Optional[nn.Module] = None,
    seed: int = 42,
) -> Tuple[Any, pd.DataFrame]:
    """Train DDPG, SAC, or TD3 on domain-randomized (K, N) A2G episodes.

    Reward, reference scheduler, dual ascent and randomization match `train_attention_ppo`.
    The history carries both `<algo>_reward` and PPO-compatible `ppo_*` columns so plotting and
    logging code works for whichever learner `cfg.rl_algo` selects.
    """
    torch.set_num_threads(1)
    set_global_seed(seed)
    if algo == "sac":
        agent: Any = SACAgent(cfg, seed=seed)
    elif algo == "td3":
        agent = TD3Agent(cfg, seed=seed)
    elif algo == "ddpg":
        agent = DDPGAgent(cfg, seed=seed)
    else:
        raise ValueError(f"Unknown off-policy algo: {algo}")
    sim = LAWNChannelSimulator(cfg)
    bitrates = cfg.discrete_bitrates()
    rng = np.random.default_rng(seed)

    records: List[Dict[str, float]] = []
    for ep_idx in range(1, cfg.ppo_episodes + 1):
        k_dr = int(rng.choice(DR_K_CHOICES))
        n_dr = int(rng.choice(DR_N_CHOICES))
        ep = sim.generate(K=k_dr, N=n_dr, T=cfg.ppo_episode_steps, seed=seed + 7000 + ep_idx)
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
        olla = OLLAController(K, target_bler=cfg.olla_target_bler, step_up=cfg.olla_step_up) if cfg.olla_enabled else None

        rich = RichStateTracker(cfg, K, N, bitrates) if cfg.ppo_rich_state else None
        outer_L = max(1, int(cfg.outer_interval))
        cached_alphas = np.ones(K, dtype=float)
        ep_reward = 0.0
        ep_alphas: List[np.ndarray] = []
        ep_outages: List[float] = []
        ep_ref_outages: List[float] = []
        ep_shortfalls: List[float] = []
        c_losses: List[float] = []
        th0, bt0 = visible_profiles(ep, 0, cfg)
        s = AttentionPPOAgent.build_uav_state(
            ep, 0, pred_cqi[0], np.full(K, 0.5), last_rb_share, N, obs_mean_t=obs_m_all[0],
            theta_vis=th0, beta_vis=bt0,
            extra=rich.features(th0, np.full(K, 0.5)) if rich is not None else None,
        )
        s_outer = s
        r_acc = np.zeros(K, dtype=np.float32)
        for t in range(T):
            is_outer = (t % outer_L == 0)
            if is_outer:
                cached_alphas, _, _, _ = agent.act(s, deterministic=False)
                s_outer = s
                r_acc = np.zeros(K, dtype=np.float32)
            alphas = cached_alphas
            ep_alphas.append(alphas)
            st = max(0, t - cfg.window_size_t0)
            r_bar_prev = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(np.mean(R_v_hist[st:t], axis=0), cfg.rbar_floor)
            th_v, bt_v = visible_profiles(ep, t, cfg)
            th_true, bt_true = ep.true_at(t)
            weights = learned_priority_weights(r_bar_prev, alphas, np.ones_like(alphas), th_v, bt_v, cfg)
            pred_in = pred_cqi[t] if (predictor is not None and cfg.use_predictor and cfg.predictor_in_weights) else None
            pred_std_in = pred_std[t] if (pred_std is not None and cfg.use_predictor and cfg.predictor_in_weights) else None
            x_tk, _, R_mcs_t, R_v, bler = inner_layer_bitrate_aware(
                ep.cqi_obs[t], weights, ep.distances_2d[t], th_v, bt_v,
                R_v_hist, t, bitrates, rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0, var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_in,
                pred_cqi_std=pred_std_in,
                pred_uncertainty_k=cfg.predictor_uncertainty_k,
                pred_up_gain=cfg.predictor_up_gain,
                pred_down_gain=cfg.predictor_down_gain,
                content_marginal_c3=cfg.content_marginal_c3,
                min_quality_threshold=cfg.min_quality_threshold,
                cqi_true_t=ep.cqi_true[t], enable_repair=cfg.enable_repair, seed_rr_frac=cfg.rr_seed_frac, rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
                obs_mean_cqi=obs_m_all[t] * 15.0, bler_steepness=cfg.bler_steepness,
                uplink_power_cap=cfg.uplink_power_cap, power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=cfg.eesm_mcs, eesm_beta=cfg.eesm_beta,
                olla_offsets=olla.offsets if olla is not None else None, rbg_size=cfg.rbg_size,
            )
            if olla is not None:
                olla.update(bler, np.sum(x_tk, axis=1) > 0, rng=rng)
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
            r_vec = r_vec.astype(np.float32)
            r_acc = r_acc + r_vec
            ep_reward += float(np.mean(r_vec))
            ep_outages.append(float(np.mean(outage_k)))
            ep_ref_outages.append(float(np.mean(R_v_ref <= 0.0)))
            ep_shortfalls.append(float(np.mean(shortfall)))

            nt = min(t + 1, T - 1)
            r_bar_next = np.maximum(np.mean(R_v_hist[max(0, nt - cfg.window_size_t0) : t + 1], axis=0), cfg.rbar_floor)
            th_n, bt_n = visible_profiles(ep, nt, cfg)
            sn = AttentionPPOAgent.build_uav_state(
                ep, nt, pred_cqi[nt], r_bar_next, last_rb_share, N,
                obs_mean_t=obs_m_all[nt], obs_mean_prev=obs_m_all[t],
                theta_vis=th_n, beta_vis=bt_n,
                extra=rich.features(th_n, r_bar_next) if rich is not None else None,
            )
            if ((t + 1) % outer_L == 0) or (t == T - 1):
                agent.store(s_outer, cached_alphas.astype(np.float32), r_acc, sn, t == T - 1)
                loss = agent.update_step()
                if loss is not None:
                    c_losses.append(loss)
            s = sn

        mean_out = float(np.mean(ep_outages))
        agent.lambda_outage, agent.lambda_quality = update_duals(
            cfg, agent.lambda_outage, agent.lambda_quality, mean_out, float(np.mean(ep_shortfalls)),
            ref_outage=float(np.mean(ep_ref_outages)),
        )
        alpha_arr = np.asarray(ep_alphas)
        q_len = max(1, K // 4)
        records.append(
            {
                "episode": ep_idx,
                f"{algo}_reward": ep_reward,
                f"{algo}_mean_alpha": float(np.mean(alpha_arr)),
                "ppo_reward": ep_reward,
                "ppo_policy_loss": 0.0,
                "ppo_value_loss": float(np.mean(c_losses)) if c_losses else 0.0,
                "ppo_mean_alpha": float(np.mean(alpha_arr)),
                "ppo_alpha_close": float(np.mean(alpha_arr[:, :q_len])),
                "ppo_alpha_edge": float(np.mean(alpha_arr[:, -q_len:])),
                "ppo_outage": mean_out,
                "lambda_outage": agent.lambda_outage,
                "lambda_quality": agent.lambda_quality,
            }
        )

    history_df = pd.DataFrame(records)
    history_df["ppo_reward_ma"] = history_df["ppo_reward"].rolling(8, min_periods=1).mean()
    return agent, history_df
