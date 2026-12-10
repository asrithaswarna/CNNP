"""Sensitivity and validity checks used in the paper's robustness section.

Run from the project folder:
    python -m uav_opt.experiments.sensitivity floor  --scenario paper
    python -m uav_opt.experiments.sensitivity harq   --scenario a2g
    python -m uav_opt.experiments.sensitivity gap
Each command prints a table and writes a CSV under results/sensitivity/.

* floor : effect of the R_bar floor (rbar_floor) on PF, PF+C3, RR, RR+C3.
* harq  : the repair gain with HARQ recovery on and off. HARQ here recovers a failed first
          transmission after the round-trip time WITHOUT spending any resource blocks, so
          "HARQ on" is optimistic and "HARQ off" (failed packet is lost) is pessimistic.
* gap   : one-step optimality gap of the repair step against the DP / Lagrangian upper bounds
          on small error-free instances (the bounds ignore link errors, so they are only
          valid on the error-free paper channel).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.channel_paper import PaperChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.inner_base import inner_layer_base
from uav_opt.inner_c3 import inner_layer_bitrate_aware, inner_layer_dp_mckp, inner_layer_lagrangian_bound
from uav_opt.schedulers import evaluate_scheduler

EVAL_SEEDS = (42, 101, 202, 303, 404)


def _ci95(x: Sequence[float]) -> float:
    return float(1.96 * np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0


def _make_cfg(scenario: str, steps: int) -> SimConfig:
    if scenario == "paper":
        return SimConfig(scenario="paper", cqi_delay_ttis=0, cqi_est_error_std=0.0, content_aware=False, eval_steps=steps)
    return SimConfig(scenario="a2g", eval_steps=steps)


def _sim(cfg: SimConfig):
    return PaperChannelSimulator(cfg) if cfg.scenario == "paper" else LAWNChannelSimulator(cfg)


def _quality(res: Dict[str, Any], warmup: int) -> Dict[str, float]:
    return {
        "quality": float(np.mean(res["Q_t"][warmup:])),
        "outage_pct": float(np.mean(res["outage_rate"]) * 100.0),
        "bler_pct": float(np.mean(res["bler_hist"][warmup:]) * 100.0),
    }


def _summarise(rows: List[Dict[str, Any]], keys: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    g = df.groupby(keys, sort=False)
    out = g.agg(quality=("quality", "mean"), outage_pct=("outage_pct", "mean"), bler_pct=("bler_pct", "mean")).reset_index()
    out["ci95_quality"] = g["quality"].agg(lambda v: _ci95(list(v))).values
    return out


def run_floor_sensitivity(scenario: str = "paper", steps: int = 500, floors: Sequence[float] = (0.01, 0.03, 0.06, 0.12, 0.25, 0.5)) -> pd.DataFrame:
    """Does the PF > RR ordering, and the repair gain, depend on the R_bar floor? (No DQN: PF/RR only.)"""
    base = _make_cfg(scenario, steps)
    sim = _sim(base)
    w = min(base.warmup_ttis, steps - 10)
    rows: List[Dict[str, Any]] = []
    for fl in floors:
        cfg = replace(base, rbar_floor=float(fl))
        for seed in EVAL_SEEDS:
            ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=steps, seed=seed)
            for mode in ("Proportional Fair (PF)", "Round Robin (RR)", "PF + C3 Repair", "RR + C3 Repair"):
                rows.append({"rbar_floor": fl, "algorithm": mode, "seed": seed, **_quality(evaluate_scheduler(ep, mode, cfg), w)})
    return _summarise(rows, ["rbar_floor", "algorithm"])


def run_harq_sensitivity(scenario: str = "a2g", steps: int = 300) -> pd.DataFrame:
    """Repair gain with HARQ recovery on (optimistic, free retransmissions) and off (pessimistic)."""
    base = _make_cfg(scenario, steps)
    sim = _sim(base)
    w = min(base.warmup_ttis, steps - 10)
    rows: List[Dict[str, Any]] = []
    for harq in (True, False):
        cfg = replace(base, harq_enabled=harq)
        for seed in EVAL_SEEDS:
            ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=steps, seed=seed)
            for mode in ("Proportional Fair (PF)", "Round Robin (RR)", "PF + C3 Repair", "RR + C3 Repair"):
                rows.append({"harq": "on" if harq else "off", "algorithm": mode, "seed": seed, **_quality(evaluate_scheduler(ep, mode, cfg), w)})
    return _summarise(rows, ["harq", "algorithm"])


def _q_sum(prev_sum: np.ndarray, rv: np.ndarray, win_len: float, theta: np.ndarray, beta: np.ndarray) -> float:
    r_bar = (prev_sum + rv) / win_len
    pos = r_bar > 1e-9
    q = np.zeros_like(r_bar)
    q[pos] = np.maximum(theta[pos] * np.log10(beta[pos] * r_bar[pos]), 0.0)
    return float(q.sum())


def run_optimality_gap(K: int = 6, N: int = 18, steps: int = 60) -> pd.DataFrame:
    """One-step gap to the DP / Lagrangian upper bounds on the error-free paper channel.

    At every TTI t >= 5 the three allocators start from the SAME history (the PF+C3 trajectory):
    greedy PF inner layer, the C3 repair, and the DP bound. The DP bound lets every UAV use its own
    best RBs, ignoring that an RB can serve only one UAV, so it is an upper bound, not an achievable optimum.
    """
    cfg = _make_cfg("paper", steps)
    sim = PaperChannelSimulator(cfg)
    bt = cfg.discrete_bitrates()
    W = cfg.window_size_t0
    rows: List[Dict[str, Any]] = []
    for seed in EVAL_SEEDS:
        ep = sim.generate(K=K, N=N, T=steps, seed=seed + 900)
        hist = evaluate_scheduler(ep, "PF + C3 Repair", cfg)["R_v_hist"]
        g_l, r_l, dp_l, lag_l = [], [], [], []
        for t in range(5, steps):
            st = max(0, t - W + 1)
            prev_sum = hist[st:t].sum(axis=0)
            win_len = float(t - st + 1)
            r_bar = np.maximum(hist[max(0, t - W):t].mean(axis=0), cfg.rbar_floor)
            wts = r_bar ** (-1.0)
            _, _, _, rv_g, _ = inner_layer_base(ep.cqi_obs[t], wts, bt, cfg.rb_bandwidth_mhz)
            _, _, _, rv_r, _ = inner_layer_bitrate_aware(
                ep.cqi_obs[t], wts, ep.distances_2d[t], ep.theta_k, ep.beta_k, hist, t, bt,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz, window_size=W, prev_sum_k=prev_sum,
            )
            q_dp, _ = inner_layer_dp_mckp(ep.cqi_obs[t], ep.theta_k, ep.beta_k, hist, t, bt, cfg.rb_bandwidth_mhz, W)
            q_lag = inner_layer_lagrangian_bound(ep.cqi_obs[t], ep.theta_k, ep.beta_k, hist, t, cfg.rb_bandwidth_mhz, W)
            g_l.append(_q_sum(prev_sum, rv_g, win_len, ep.theta_k, ep.beta_k))
            r_l.append(_q_sum(prev_sum, rv_r, win_len, ep.theta_k, ep.beta_k))
            dp_l.append(q_dp)
            lag_l.append(q_lag)
        g, r, dp, lag = map(float, (np.mean(g_l), np.mean(r_l), np.mean(dp_l), np.mean(lag_l)))
        rows.append({
            "seed": seed, "greedy_q": g, "repair_q": r, "dp_upper_bound_q": dp, "lagrangian_bound_q": lag,
            "gap_closed_pct": 100.0 * (r - g) / (dp - g) if dp > g + 1e-9 else float("nan"),
        })
    df = pd.DataFrame(rows)
    mean = df.drop(columns="seed").mean().to_frame().T
    mean.insert(0, "seed", "mean")
    mean["gap_closed_ci95"] = _ci95(list(df["gap_closed_pct"].dropna()))
    return pd.concat([df, mean], ignore_index=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=("floor", "harq", "gap"))
    ap.add_argument("--scenario", choices=("paper", "a2g"), default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("results") / "sensitivity")
    a = ap.parse_args(argv)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.check == "floor":
        df = run_floor_sensitivity(a.scenario or "paper", a.steps or 500)
    elif a.check == "harq":
        df = run_harq_sensitivity(a.scenario or "a2g", a.steps or 300)
    else:
        df = run_optimality_gap(steps=a.steps or 60)
    path = a.output_dir / f"{a.check}_{a.scenario or 'default'}.csv"
    df.to_csv(path, index=False)
    print(df.round(3).to_string(index=False))
    print(f"\nSaved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
