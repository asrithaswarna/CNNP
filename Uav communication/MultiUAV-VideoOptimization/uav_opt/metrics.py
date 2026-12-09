"""Fairness and Evaluation Metrics."""

from __future__ import annotations

import numpy as np


def jain_fairness_index(values: np.ndarray) -> float:
    """Jain's Fairness Index J = (sum x)^2 / (K * sum x^2) in [0, 1]."""
    arr = np.asarray(values, dtype=float)
    denom = len(arr) * float(np.sum(arr**2))
    if denom <= 1e-12:
        return 0.0
    return float(min(1.0, max(0.0, (float(np.sum(arr)) ** 2) / denom)))
