"""Base Paper CQI Random-Walk Channel Model (Mao, Wu, Shen, IEEE JSTSP 2026)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from uav_opt.channel_a2g import ChannelEpisode
from uav_opt.config import SimConfig
from uav_opt.tables import DISTANCES_M
from uav_opt.video import assign_uav_video_classes


class PaperChannelSimulator:
    """Error-free CQI random-walk channel: q_t = clip(q_{t-1} + dq_per_RB + dq_common, q_min, q_max(d))."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg

    def generate(
        self,
        K: Optional[int] = None,
        N: Optional[int] = None,
        T: Optional[int] = None,
        seed: int = 42,
    ) -> ChannelEpisode:
        """Generate an error-free Base Paper CQI random-walk ChannelEpisode."""
        K = self.cfg.num_uavs if K is None else K
        N = self.cfg.total_rbs if N is None else N
        T = self.cfg.eval_steps if T is None else T
        rng = np.random.default_rng(seed)

        ring_idx = np.array([min(3, (k * 4) // K) for k in range(K)], dtype=int)
        base_radii = np.array([DISTANCES_M[i] for i in ring_idx], dtype=float)
        qmax_table = np.asarray(self.cfg.paper_qmax_by_ring, dtype=int)
        q_max_k = qmax_table[ring_idx]
        q_min = int(self.cfg.paper_qmin)

        steps = np.array([-1, 0, 1], dtype=int)
        p_rb = np.asarray(self.cfg.paper_dq_rb_probs, dtype=float)
        p_cm = np.asarray(self.cfg.paper_dq_common_probs, dtype=float)

        cqi = np.zeros((T, K, N), dtype=int)
        # Initialize each UAV's CQI uniformly within [q_min, q_max(d)]
        for k in range(K):
            cqi[0, k] = rng.integers(q_min, int(q_max_k[k]) + 1, size=N)

        # Vectorized draw of all T-1 random-walk increments
        if T > 1:
            dq_rb = rng.choice(steps, size=(T - 1, K, N), p=p_rb)
            dq_common = rng.choice(steps, size=(T - 1, K, 1), p=p_cm)
            q_max_b = q_max_k[:, None]
            for t in range(1, T):
                cqi[t] = np.clip(cqi[t - 1] + dq_rb[t - 1] + dq_common[t - 1], q_min, q_max_b)

        positions = np.zeros((T, K, 3), dtype=float)
        angles = np.array([(2.0 * np.pi * k) / K for k in range(K)], dtype=float)
        positions[:, :, 0] = (base_radii * np.cos(angles))[None, :]
        positions[:, :, 1] = (base_radii * np.sin(angles))[None, :]
        positions[:, :, 2] = self.cfg.altitude_mean_m

        distances_2d = np.broadcast_to(base_radii[None, :], (T, K)).copy()
        elev_rad = np.arctan2(self.cfg.altitude_mean_m, distances_2d)
        theta_k, beta_k, video_classes = assign_uav_video_classes(K, content_aware=False)

        return ChannelEpisode(
            cqi_true=cqi,
            cqi_obs=cqi.copy(),
            sinr_db=np.zeros((T, K), dtype=float),
            pl_db=np.zeros((T, K), dtype=float),
            p_los=np.ones((T, K), dtype=float),
            positions=positions,
            distances_2d=distances_2d,
            elev_rad=elev_rad,
            theta_k=theta_k,
            beta_k=beta_k,
            video_classes=video_classes,
            cqi_delay=0,
        )
