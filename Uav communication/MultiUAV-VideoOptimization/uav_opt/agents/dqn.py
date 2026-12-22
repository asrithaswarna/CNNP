"""Base Paper Outer Layer: Scalar-Action DQN Agent (Mao et al., IEEE JSTSP 2026)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.channel_paper import PaperChannelSimulator
from uav_opt.config import SimConfig, set_global_seed
from uav_opt.inner_c3 import inner_layer_bitrate_aware
from uav_opt.link import compute_mcs_and_video_rate
from uav_opt.tables import CQI_SE_TABLE


class DQNNetwork(nn.Module):
    """Base Paper Two-Hidden-Layer MLP Q-Network Q_lambda(s, a) (Eq. 26)."""

    def __init__(self, state_dim: int, action_dim: int, hidden: Tuple[int, int] = (256, 256)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BasePaperDQNAgent:
    """PyTorch DQN Outer-Layer Scheduler reproducing Base Paper Algorithm 1."""

    def __init__(self, cfg: SimConfig, seed: int = 42, max_uavs: int = 24) -> None:
        self.cfg = cfg
        self.alpha_grid = np.asarray(cfg.dqn_alpha_grid, dtype=float)
        self.alpha_max = float(max(self.alpha_grid.max(), 1.0))
        self.max_uavs = max(max_uavs, cfg.num_uavs)
        # Paper Eq. (22): S_t = {R_{t-1}, R^MCS_{t-1, 1..K}, A_{t-1}}
        self.state_dim = 2 + self.max_uavs
        self.action_dim = len(self.alpha_grid)
        self.rng = np.random.default_rng(seed)

        self.policy_net = DQNNetwork(self.state_dim, self.action_dim, cfg.dqn_hidden)
        self.target_net = DQNNetwork(self.state_dim, self.action_dim, cfg.dqn_hidden)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=cfg.dqn_lr)
        self.loss_fn = nn.MSELoss()

        # Pre-allocated circular NumPy replay buffer for high-throughput training
        cap = cfg.dqn_replay_capacity
        self._buf_s = np.zeros((cap, self.state_dim), dtype=np.float32)
        self._buf_a = np.zeros(cap, dtype=np.int64)
        self._buf_r = np.zeros(cap, dtype=np.float32)
        self._buf_sn = np.zeros((cap, self.state_dim), dtype=np.float32)
        self._buf_d = np.zeros(cap, dtype=np.float32)
        self._buf_cap = cap
        self._buf_ptr = 0
        self._buf_len = 0

        self.epsilon = cfg.dqn_eps_start
        self.updates = 0
        self.steps_seen = 0

    def build_state(self, last_reward: float, r_mcs_k: np.ndarray, last_alpha: float) -> np.ndarray:
        """Build Base Paper Eq. (22) state vector: {last_reward, MCS rates, last_action}."""
        s = np.zeros(self.state_dim, dtype=np.float32)
        s[0] = float(last_reward) / 10.0
        k_len = min(len(r_mcs_k), self.max_uavs)
        s[1 : 1 + k_len] = np.asarray(r_mcs_k[:k_len], dtype=np.float32) / 10.0
        s[-1] = float(last_alpha) / self.alpha_max
        return s

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))
        with torch.no_grad():
            q_vals = self.policy_net(torch.from_numpy(state).unsqueeze(0))
        return int(torch.argmax(q_vals, dim=1).item())

    def store_and_train(self, s: np.ndarray, a: int, r: float, s_next: np.ndarray, done: bool) -> Optional[float]:
        p = self._buf_ptr
        self._buf_s[p] = s
        self._buf_a[p] = a
        self._buf_r[p] = r
        self._buf_sn[p] = s_next
        self._buf_d[p] = float(done)
        self._buf_ptr = (p + 1) % self._buf_cap
        if self._buf_len < self._buf_cap:
            self._buf_len += 1

        self.steps_seen += 1
        if self._buf_len < self.cfg.dqn_batch_size or (self.steps_seen % self.cfg.dqn_replay_freq != 0):
            return None

        idx = self.rng.integers(0, self._buf_len, size=self.cfg.dqn_batch_size)
        states = torch.from_numpy(self._buf_s[idx])
        actions = torch.from_numpy(self._buf_a[idx]).unsqueeze(1)
        rewards = torch.from_numpy(self._buf_r[idx])
        next_states = torch.from_numpy(self._buf_sn[idx])
        dones = torch.from_numpy(self._buf_d[idx])

        q_pred = self.policy_net(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            q_next = self.target_net(next_states).max(dim=1).values
            q_target = rewards + self.cfg.dqn_gamma * q_next * (1.0 - dones)

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self.updates += 1
        if self.updates % self.cfg.dqn_target_sync == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return float(loss.item())


def _fast_quality_sum(r_bar: np.ndarray, theta_k: np.ndarray, beta_k: np.ndarray) -> float:
    pos = r_bar > 1e-9
    if not np.any(pos):
        return 0.0
    return float(np.sum(np.maximum(theta_k[pos] * np.log10(beta_k[pos] * r_bar[pos]), 0.0)))


def train_base_dqn(
    cfg: SimConfig, seed: int = 42, inner: str = "base"
) -> Tuple[BasePaperDQNAgent, pd.DataFrame]:
    """Train the DQN outer layer with Algorithm 1 (reward R_t = Q_t - Q_t^o).

    inner="base": the paper's per-RB argmax inner layer (default, faithful reproduction).
    inner="c3":   the C3 repair step is inside the training loop, and the reference Q_t^o is
                  PF (alpha0=1) with the SAME repair, so the reward isolates the value of alpha
                  rather than the value of the repair.
    """
    if inner not in ("base", "c3"):
        raise ValueError("inner must be 'base' or 'c3'")
    use_c3 = inner == "c3"
    torch.set_num_threads(1)
    set_global_seed(seed)
    agent = BasePaperDQNAgent(cfg, seed=seed)
    sim = PaperChannelSimulator(cfg) if cfg.scenario == "paper" else LAWNChannelSimulator(cfg)
    bitrates = cfg.discrete_bitrates()
    W = cfg.window_size_t0
    rbar_floor = cfg.rbar_floor
    rb_bw = cfg.rb_bandwidth_mhz
    bler_slope = cfg.bler_steepness

    records: List[Dict[str, float]] = []
    decay_eps = max(cfg.dqn_eps_decay_episodes, 1)
    eps_step = (cfg.dqn_eps_start - cfg.dqn_eps_end) / decay_eps

    for ep_idx in range(1, cfg.dqn_episodes + 1):
        ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.dqn_episode_steps, seed=seed + 1000 + ep_idx)
        T, K, N = ep.cqi_obs.shape
        r_cqi_obs_all = CQI_SE_TABLE[ep.cqi_obs]
        r_cqi_true_all = CQI_SE_TABLE[ep.cqi_true] if cfg.scenario == "a2g" else None
        rb_arange = np.arange(N)

        R_v_hist = np.zeros((T, K), dtype=float)
        R_v_ref_hist = np.zeros((T, K), dtype=float)
        win_sum = np.zeros(K, dtype=float)
        win_sum_ref = np.zeros(K, dtype=float)

        s = agent.build_state(0.0, np.zeros(K, dtype=float), 1.0)
        ep_reward = 0.0
        ep_q_sum = 0.0
        ep_q_ref_sum = 0.0
        ep_losses: List[float] = []
        ep_alphas: List[float] = []

        for t in range(T):
            a_idx = agent.select_action(s, training=True)
            alpha_t = float(agent.alpha_grid[a_idx])
            ep_alphas.append(alpha_t)

            if t == 0:
                r_bar_prev = np.full(K, 0.5, dtype=float)
                r_bar_ref = np.full(K, 0.5, dtype=float)
            else:
                cnt = min(t, W)
                r_bar_prev = np.maximum(win_sum / cnt, rbar_floor)
                r_bar_ref = np.maximum(win_sum_ref / cnt, rbar_floor)

            # C4: decisions use the scheduler-visible profile; quality is scored with the TRUE profile
            th_v, bt_v = ep.visible_profiles(
                t, cfg.content_aware, cfg.theta_base, cfg.beta_base, cfg.content_report_delay_ttis
            )
            th_true, bt_true = ep.true_at(t)
            r_obs = r_cqi_obs_all[t]
            r_true = r_cqi_true_all[t] if r_cqi_true_all is not None else None

            # Adaptive DQN inner layer
            if use_c3:
                prev_sum = R_v_hist[max(0, t - W + 1) : t].sum(axis=0)
                _, _, R_mcs, R_v, _ = inner_layer_bitrate_aware(
                    ep.cqi_obs[t], (r_bar_prev ** (-alpha_t)) * ((th_v / cfg.theta_base) ** cfg.content_weight_power),
                    ep.distances_2d[t], th_v, bt_v,
                    R_v_hist, t, bitrates, rb_bandwidth_mhz=rb_bw, window_size=W,
                    var_penalty=cfg.var_penalty, distance_boost=cfg.distance_boost,
                    cqi_true_t=ep.cqi_true[t] if r_true is not None else None,
                    enable_repair=True, prev_sum_k=prev_sum, bler_steepness=bler_slope,
                    seed_rr_frac=cfg.rr_seed_frac, rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
                    rbg_size=cfg.rbg_size,
                )
            else:
                winners = np.argmax((r_bar_prev ** (-alpha_t))[:, None] * r_obs, axis=0)
                x_tk = np.zeros((K, N), dtype=int)
                x_tk[winners, rb_arange] = 1
                _, R_mcs, R_v, _ = compute_mcs_and_video_rate(
                    x_tk, r_obs, bitrates, rb_bw, r_cqi_true=r_true, bler_steepness=bler_slope
                )
            R_v_hist[t] = R_v
            win_sum = win_sum + R_v - (R_v_hist[t - W] if t >= W else 0.0)
            cnt_curr = min(t + 1, W)
            Q_curr = _fast_quality_sum(win_sum / cnt_curr, th_true, bt_true)

            # Static alpha_0 = 1.0 (PF) reference Q_t^o (Base Paper Eq. 24)
            if use_c3:
                prev_sum_ref = R_v_ref_hist[max(0, t - W + 1) : t].sum(axis=0)
                _, _, _, R_v_ref, _ = inner_layer_bitrate_aware(
                    ep.cqi_obs[t], (r_bar_ref ** (-1.0)) * ((th_v / cfg.theta_base) ** cfg.content_weight_power),
                    ep.distances_2d[t], th_v, bt_v,
                    R_v_ref_hist, t, bitrates, rb_bandwidth_mhz=rb_bw, window_size=W,
                    var_penalty=cfg.var_penalty, distance_boost=cfg.distance_boost,
                    cqi_true_t=ep.cqi_true[t] if r_true is not None else None,
                    enable_repair=True, prev_sum_k=prev_sum_ref, bler_steepness=bler_slope,
                    seed_rr_frac=cfg.rr_seed_frac, rb_cap_factor=cfg.rb_cap_factor, cqi_backoff=cfg.cqi_backoff,
                    rbg_size=cfg.rbg_size,
                )
            else:
                winners_ref = np.argmax((r_bar_ref ** (-1.0))[:, None] * r_obs, axis=0)
                x_ref = np.zeros((K, N), dtype=int)
                x_ref[winners_ref, rb_arange] = 1
                _, _, R_v_ref, _ = compute_mcs_and_video_rate(
                    x_ref, r_obs, bitrates, rb_bw, r_cqi_true=r_true, bler_steepness=bler_slope
                )
            R_v_ref_hist[t] = R_v_ref
            win_sum_ref = win_sum_ref + R_v_ref - (R_v_ref_hist[t - W] if t >= W else 0.0)
            Q_ref = _fast_quality_sum(win_sum_ref / cnt_curr, th_true, bt_true)

            reward = float(Q_curr - Q_ref)
            ep_reward += reward
            ep_q_sum += Q_curr
            ep_q_ref_sum += Q_ref

            s_next = agent.build_state(reward, R_mcs, alpha_t)
            done = t == T - 1
            loss = agent.store_and_train(s, a_idx, reward, s_next, done)
            if loss is not None:
                ep_losses.append(loss)
            s = s_next

        agent.epsilon = max(cfg.dqn_eps_end, agent.epsilon - eps_step)
        records.append(
            {
                "episode": ep_idx,
                "dqn_reward": ep_reward,
                "dqn_mean_q": ep_q_sum / max(T, 1),
                "pf_mean_q": ep_q_ref_sum / max(T, 1),
                "dqn_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
                "dqn_mean_alpha": float(np.mean(ep_alphas)),
                "dqn_epsilon": agent.epsilon,
            }
        )

    history_df = pd.DataFrame(records)
    history_df["dqn_reward_ma"] = history_df["dqn_reward"].rolling(10, min_periods=1).mean()
    return agent, history_df
