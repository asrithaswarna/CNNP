"""C1 Off-Policy Continuous-Alpha Agents: SAC & TD3 (per-UAV permutation-invariant)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from uav_opt.agents.ppo import AttentionPPOAgent, STATE_FEAT_DIM
from uav_opt.agents.predictor import predict_cqi_sequence
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig, set_global_seed
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import OLLAController
from uav_opt.metrics import jain_fairness_index
from uav_opt.video import compute_video_quality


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
    """Shared replay buffer and act() interface for SAC and TD3."""

    def __init__(self, cfg: SimConfig, seed: int = 42, stochastic: bool = True) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.actor = PerUAVActor(STATE_FEAT_DIM, 64, cfg.ppo_alpha_max, stochastic=stochastic)
        self.critic = TwinQCritic(STATE_FEAT_DIM, 64)
        self.critic_target = TwinQCritic(STATE_FEAT_DIM, 64)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        self.replay: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        self.max_replay = 10_000
        self.batch_size = 32
        self.gamma = cfg.ppo_gamma
        self.tau = 0.01

    def store(self, s: np.ndarray, a: np.ndarray, r: np.ndarray, sn: np.ndarray, done: bool) -> None:
        if len(self.replay) >= self.max_replay:
            self.replay.pop(0)
        self.replay.append((s, a, r, sn, float(done)))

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
        if len(self.replay) < self.batch_size:
            return None
        idx = self.rng.integers(0, len(self.replay), size=self.batch_size)
        s = torch.from_numpy(np.asarray([self.replay[i][0] for i in idx], dtype=np.float32))
        a = torch.from_numpy(np.asarray([self.replay[i][1] for i in idx], dtype=np.float32))
        r = torch.from_numpy(np.asarray([self.replay[i][2] for i in idx], dtype=np.float32))
        sn = torch.from_numpy(np.asarray([self.replay[i][3] for i in idx], dtype=np.float32))
        d = torch.tensor([self.replay[i][4] for i in idx], dtype=torch.float32).unsqueeze(-1)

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
        self.actor_target = PerUAVActor(STATE_FEAT_DIM, 64, cfg.ppo_alpha_max, stochastic=False)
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
        if len(self.replay) < self.batch_size:
            return None
        self.step_count += 1
        idx = self.rng.integers(0, len(self.replay), size=self.batch_size)
        s = torch.from_numpy(np.asarray([self.replay[i][0] for i in idx], dtype=np.float32))
        a = torch.from_numpy(np.asarray([self.replay[i][1] for i in idx], dtype=np.float32))
        r = torch.from_numpy(np.asarray([self.replay[i][2] for i in idx], dtype=np.float32))
        sn = torch.from_numpy(np.asarray([self.replay[i][3] for i in idx], dtype=np.float32))
        d = torch.tensor([self.replay[i][4] for i in idx], dtype=torch.float32).unsqueeze(-1)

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
        self.actor_target = PerUAVActor(STATE_FEAT_DIM, 64, cfg.ppo_alpha_max, stochastic=False)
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
        if len(self.replay) < self.batch_size:
            return None
        idx = self.rng.integers(0, len(self.replay), size=self.batch_size)
        s = torch.from_numpy(np.asarray([self.replay[i][0] for i in idx], dtype=np.float32))
        a = torch.from_numpy(np.asarray([self.replay[i][1] for i in idx], dtype=np.float32))
        r = torch.from_numpy(np.asarray([self.replay[i][2] for i in idx], dtype=np.float32))
        sn = torch.from_numpy(np.asarray([self.replay[i][3] for i in idx], dtype=np.float32))
        d = torch.tensor([self.replay[i][4] for i in idx], dtype=torch.float32).unsqueeze(-1)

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
    """Train DDPG, SAC, or TD3 continuous-alpha agent on fixed-K A2G episodes."""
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
        ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.ppo_episode_steps, seed=seed + 7000 + ep_idx)
        pred_cqi = (
            predict_cqi_sequence(predictor, ep, cfg.lstm_history)
            if (predictor is not None and cfg.use_predictor)
            else np.mean(ep.cqi_obs, axis=2)
        )
        obs_m_all = np.mean(ep.cqi_obs, axis=2) / 15.0
        T, K, N = ep.cqi_obs.shape
        R_v_hist = np.zeros((T, K), dtype=float)
        last_rb_share = np.full(K, 1.0 / K, dtype=float)
        olla = OLLAController(K, target_bler=cfg.olla_target_bler, step_up=cfg.olla_step_up) if cfg.olla_enabled else None

        ep_reward = 0.0
        ep_alphas = []
        s = AttentionPPOAgent.build_uav_state(
            ep, 0, pred_cqi[0], np.full(K, 0.5), last_rb_share, N, obs_mean_t=obs_m_all[0]
        )
        for t in range(T):
            alphas, _, _, _ = agent.act(s, deterministic=False)
            ep_alphas.append(alphas)
            st = max(0, t - cfg.window_size_t0)
            r_bar_prev = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(np.mean(R_v_hist[st:t], axis=0), cfg.rbar_floor)
            weights = (r_bar_prev ** (-alphas)) * (ep.theta_k / cfg.theta_base)
            pred_in = pred_cqi[t] if (predictor is not None and cfg.use_predictor and cfg.predictor_in_weights) else None
            x_tk, _, _, R_v, bler = inner_layer_bitrate_aware(
                ep.cqi_obs[t], weights, ep.distances_2d[t], ep.theta_k, ep.beta_k,
                R_v_hist, t, bitrates, rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0, var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost, pred_cqi_mean=pred_in,
                cqi_true_t=ep.cqi_true[t], enable_repair=cfg.enable_repair,
                obs_mean_cqi=obs_m_all[t] * 15.0, bler_steepness=cfg.bler_steepness,
                uplink_power_cap=cfg.uplink_power_cap, power_ref_rbs=cfg.power_ref_rbs,
                eesm_mcs=cfg.eesm_mcs, eesm_beta=cfg.eesm_beta,
                olla_offsets=olla.offsets if olla is not None else None, rbg_size=cfg.rbg_size,
            )
            if olla is not None:
                olla.update(bler, np.sum(x_tk, axis=1) > 0, rng=rng)
            R_v_hist[t] = R_v
            last_rb_share = np.sum(x_tk, axis=1) / float(N)
            Q_tk, Q_t, _ = compute_video_quality(R_v_hist, t, cfg.window_size_t0, ep.theta_k, ep.beta_k)
            outage_k = (R_v <= 0.0).astype(float)
            r_vec = (0.85 * (Q_t / K) + 0.15 * Q_tk - 0.30 * cfg.ppo_outage_penalty * outage_k + cfg.ppo_fairness_bonus * jain_fairness_index(Q_tk)).astype(np.float32)
            ep_reward += float(np.mean(r_vec))

            nt = min(t + 1, T - 1)
            r_bar_next = np.maximum(np.mean(R_v_hist[max(0, nt - cfg.window_size_t0) : t + 1], axis=0), cfg.rbar_floor)
            sn = AttentionPPOAgent.build_uav_state(
                ep, nt, pred_cqi[nt], r_bar_next, last_rb_share, N,
                obs_mean_t=obs_m_all[nt], obs_mean_prev=obs_m_all[t],
            )
            agent.store(s, alphas.astype(np.float32), r_vec, sn, t == T - 1)
            if t % 4 == 0:
                agent.update_step()
            s = sn

        alpha_arr = np.asarray(ep_alphas)
        records.append(
            {
                "episode": ep_idx,
                f"{algo}_reward": ep_reward,
                f"{algo}_mean_alpha": float(np.mean(alpha_arr)),
            }
        )
    return agent, pd.DataFrame(records)
