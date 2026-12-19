"""3GPP TS 38.214 Physical Layer Tables (CQI/MCS) & Video Complexity Profiles."""

from __future__ import annotations

from bisect import bisect_right
from typing import Dict, Tuple

import numpy as np

# 3GPP TS 38.214 Table 5.2.2.1-3: 4-bit CQI index (0..15) -> Spectral Efficiency (bps/Hz)
# Index 0 denotes 'out of range'; indices 1..15 correspond to increasing SINR.
CQI_SE_TABLE = np.array(
    [
        0.0000, 0.1523, 0.3770, 0.8770, 1.4766, 1.9141,
        2.4063, 2.7305, 3.3223, 3.9023, 4.5234,
        5.1152, 5.5547, 6.2266, 6.9141, 7.4063,
    ],
    dtype=float,
)

# 3GPP TS 38.214 Table 6.1.4.1-1: 5-bit MCS index (0..27) -> Spectral Efficiency (bps/Hz)
# Captures modulation order (QPSK, 16QAM, 64QAM, 256QAM) and target code rate.
MCS_SE_TABLE = np.array(
    [
        0.2344, 0.3066, 0.3770, 0.4902, 0.6016, 0.7402, 0.8770, 1.0273, 1.1758, 1.3262,
        1.3281, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063, 2.5703, 2.7305, 3.0293, 3.3223,
        3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152, 5.3320, 5.5547,
    ],
    dtype=float,
)

MCS_SE_TUPLE: Tuple[float, ...] = tuple(float(v) for v in MCS_SE_TABLE)
CQI_SE_TUPLE: Tuple[float, ...] = tuple(float(v) for v in CQI_SE_TABLE)
_CQI_SE_DIFF = np.append(np.diff(CQI_SE_TABLE), 0.0)
_CQI_IDX_ROW = np.arange(16, dtype=float)[None, :]
_MCS_BIN_LO: Tuple[int, ...] = tuple(bisect_right(MCS_SE_TUPLE, (b / 32.0) + 1e-9) - 1 for b in range(200))
_BITRATE_META_CACHE: Dict[Tuple[int, float, float], Tuple[Tuple[float, ...], int, bool, float]] = {}

# Monotonic 14-boundary SINR (dB) -> CQI (1..15) mapping thresholds
CQI_SINR_THRESHOLDS = np.array(
    [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
    dtype=float,
)

# Content-aware video quality classes (Contribution C4):
# Each scene complexity class has calibrated logarithmic parameters (theta_k, beta_k):
#   Q_{t,k} = max{ theta_k * log10(beta_k * R_bar^V_{t,k}), 0 }
# Medium matches the Base Paper reference values (theta=0.976, beta=143.2).
VIDEO_COMPLEXITY_PROFILES: Dict[str, Tuple[float, float]] = {
    "Low (Static/Rural)": (0.850, 180.0),
    "Medium (Traffic)": (0.976, 143.2),
    "High (Dense Urban)": (1.150, 105.0),
}


def load_video_profiles(path: str) -> Dict[str, Tuple[float, float]]:
    """Load fitted per-class (theta, beta) from the JSON written by `fit_video_quality --json`.

    Replace the synthetic defaults in place, so every module sharing `VIDEO_COMPLEXITY_PROFILES` sees the fitted
    values. Call it before generating channel episodes.
    """
    import json

    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    profiles = {str(k): (float(v["theta"]), float(v["beta"])) for k, v in raw.items()}
    if not profiles or any(th <= 0.0 or bt <= 0.0 for th, bt in profiles.values()):
        raise ValueError(f"{path}: need at least one class with positive theta and beta")
    VIDEO_COMPLEXITY_PROFILES.clear()
    VIDEO_COMPLEXITY_PROFILES.update(profiles)
    return dict(VIDEO_COMPLEXITY_PROFILES)


import os as _os  # noqa: E402

if _os.environ.get("UAV_VIDEO_PROFILES"):
    load_video_profiles(_os.environ["UAV_VIDEO_PROFILES"])

# Standard Base Paper deployment rings (m)
DISTANCES_M = (400.0, 800.0, 1200.0, 1600.0)


def get_bitrate_meta(bitrates_avail: np.ndarray) -> Tuple[Tuple[float, ...], int, bool, float]:
    """Cached metadata for discrete bitrate ladder."""
    key = (len(bitrates_avail), float(bitrates_avail[0]), float(bitrates_avail[-1]))
    meta = _BITRATE_META_CACHE.get(key)
    if meta is None:
        tup = tuple(float(v) for v in bitrates_avail)
        n_bt = len(tup)
        is_unif = False
        inv_step = 0.0
        if n_bt >= 2:
            step0 = tup[0]
            if step0 > 1e-6 and all(abs((tup[i + 1] - tup[i]) - step0) < 1e-4 for i in range(n_bt - 1)):
                is_unif = True
                inv_step = 1.0 / step0
        meta = (tup, n_bt, is_unif, inv_step)
        _BITRATE_META_CACHE[key] = meta
    return meta
