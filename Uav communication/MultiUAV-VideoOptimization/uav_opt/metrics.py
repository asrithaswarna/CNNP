"""Fairness and Evaluation Metrics."""

from __future__ import annotations

import math

import numpy as np


def jain_fairness_index(values: np.ndarray) -> float:
    """Jain's Fairness Index J = (sum x)^2 / (K * sum x^2) in [0, 1]."""
    arr = np.asarray(values, dtype=float)
    denom = len(arr) * float(np.sum(arr**2))
    if denom <= 1e-12:
        return 0.0
    return float(min(1.0, max(0.0, (float(np.sum(arr)) ** 2) / denom)))


def signalling_bits_per_tti(num_uavs: int, num_rbs: int, cqi_bits: int = 4, mcs_bits: int = 5) -> float:
    """Uplink CQI reports plus the downlink grant the base station sends back.

    Each UAV reports a 4-bit CQI on every resource block. The grant names the
    owner of each block and one 5-bit MCS index per UAV.
    """
    owner_bits = math.ceil(math.log2(max(int(num_uavs), 2)))
    return float(num_uavs * num_rbs * cqi_bits + num_rbs * owner_bits + num_uavs * mcs_bits)
