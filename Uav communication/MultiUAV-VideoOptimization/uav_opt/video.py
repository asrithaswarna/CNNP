"""Video Bitrate Adaptation & Logarithmic Quality Utility Model."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from uav_opt.tables import VIDEO_COMPLEXITY_PROFILES


def assign_uav_video_classes(K: int, content_aware: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Assign content-aware video rate-quality curves (theta_k, beta_k) per UAV (C4)."""
    if not content_aware:
        return (
            np.full(K, 0.976, dtype=float),
            np.full(K, 143.2, dtype=float),
            ["Medium (Traffic)"] * K,
        )
    names = list(VIDEO_COMPLEXITY_PROFILES.keys())
    theta_k = np.zeros(K, dtype=float)
    beta_k = np.zeros(K, dtype=float)
    labels: List[str] = []
    for k in range(K):
        cls_name = names[k % len(names)]
        th, bt = VIDEO_COMPLEXITY_PROFILES[cls_name]
        theta_k[k] = th
        beta_k[k] = bt
        labels.append(cls_name)
    return theta_k, beta_k, labels


def compute_video_quality(
    R_v_history: np.ndarray,
    t: int,
    window_size: int = 10,
    theta_k: Optional[np.ndarray] = None,
    beta_k: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute sliding-window bitrate R_bar^V (Eq. 17) and quality Q_{t,k} (Eq. 16, 18)."""
    start_idx = max(0, t - window_size + 1)
    R_bar_k = np.mean(R_v_history[start_idx : t + 1, :], axis=0)
    th = 0.976 if theta_k is None else theta_k
    bt = 143.2 if beta_k is None else beta_k

    Q_tk = np.zeros_like(R_bar_k, dtype=float)
    pos = R_bar_k > 1e-9
    if np.any(pos):
        th_pos = th[pos] if isinstance(th, np.ndarray) else th
        bt_pos = bt[pos] if isinstance(bt, np.ndarray) else bt
        Q_tk[pos] = np.maximum(th_pos * np.log10(bt_pos * R_bar_k[pos]), 0.0)
    return Q_tk, float(np.sum(Q_tk)), R_bar_k
