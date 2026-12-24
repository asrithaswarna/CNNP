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


def _reference_profile() -> Tuple[float, float]:
    """(theta, beta) the heterogeneity level scales around: the Medium class, else the mean of all classes."""
    if "Medium (Traffic)" in VIDEO_COMPLEXITY_PROFILES:
        return VIDEO_COMPLEXITY_PROFILES["Medium (Traffic)"]
    vals = np.asarray(list(VIDEO_COMPLEXITY_PROFILES.values()), dtype=float)
    return float(vals[:, 0].mean()), float(vals[:, 1].mean())


def build_content_profiles(
    K: int,
    T: int,
    hetero: float = 1.0,
    dynamic: bool = False,
    dwell_ttis: int = 150,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """True per-UAV, per-TTI rate-quality parameters (theta, beta) with shape (T, K) each.

    `hetero` scales how far each content class sits from the reference (Medium) class: 0 makes every UAV
    identical, 1 is the shipped class table, 2 doubles the spread. With `dynamic`, each UAV re-draws its class at
    random scene changes (geometric dwell, mean `dwell_ttis`). The RNG is separate from the channel RNG, so the
    channel realisation for a given seed does not depend on these settings.
    """
    names = list(VIDEO_COMPLEXITY_PROFILES.keys())
    cls_th = np.array([VIDEO_COMPLEXITY_PROFILES[n][0] for n in names], dtype=float)
    cls_bt = np.array([VIDEO_COMPLEXITY_PROFILES[n][1] for n in names], dtype=float)
    ref_th, ref_bt = _reference_profile()
    cls_th = np.maximum(ref_th + hetero * (cls_th - ref_th), 0.2)
    cls_bt = np.maximum(ref_bt + hetero * (cls_bt - ref_bt), 20.0)

    cls_idx = np.empty((T, K), dtype=int)
    start = np.arange(K) % len(names)
    cls_idx[:] = start[None, :]
    if dynamic and len(names) > 1:
        rng = np.random.default_rng(seed + 7919)
        p_switch = 1.0 / max(float(dwell_ttis), 1.0)
        cur = start.copy()
        for t in range(T):
            switch = rng.random(K) < p_switch
            if np.any(switch):
                cur = np.where(switch, rng.integers(0, len(names), size=K), cur)
            cls_idx[t] = cur
    labels = [names[i] for i in cls_idx[0]]
    return cls_th[cls_idx], cls_bt[cls_idx], labels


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


def content_priority_multiplier(
    r_bar: np.ndarray,
    theta: np.ndarray,
    beta: np.ndarray,
    theta_base: float,
    quality_target: float,
    deficit_gain: float,
    mission_priority: bool = False,
    mission_weights: Tuple[float, float, float] = (0.7, 1.0, 2.0),
) -> np.ndarray:
    """Weight visible content by utility slope and its estimated quality deficit.

    The deficit is computed from the previous bitrate window, so it is available
    before allocation. A zero gain recovers the original theta-only weight.
    """
    rate = np.maximum(np.asarray(r_bar, dtype=float), 0.0)
    quality = np.maximum(theta * np.log10(np.maximum(beta * rate, 1e-12)), 0.0)
    deficit = np.clip((quality_target - quality) / max(quality_target, 1e-9), 0.0, 1.0)
    weights = (theta / theta_base) * (1.0 + max(deficit_gain, 0.0) * deficit)
    if mission_priority:
        # Match the class thresholds and weights used by weighted_qoe.
        low, medium, high = mission_weights
        weights = weights * np.where(theta > 1.05, high, np.where(theta < 0.90, low, medium))
    return weights
