"""Fit the video-quality model Q = theta * log10(beta * R) to measured (bitrate, quality) points.

Use it to replace the synthetic per-class (theta, beta) in `uav_opt/tables.py` with values fitted from real
VMAF/SSIM (or MOS) measurements of your video classes:

    python -m uav_opt.experiments.fit_video_quality measurements.csv [--rate-col rate_mbps] [--quality-col quality]
        [--class-col content_class]

The CSV needs one row per (class, bitrate) measurement. Quality must be on the same scale the simulator uses
(the base paper's scale, roughly 0 to 3 per UAV). Rescale VMAF (0-100) first, e.g. `quality = vmaf / 100 * Q_max`.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def fit_theta_beta(rates_mbps: np.ndarray, quality: np.ndarray) -> Tuple[float, float, float]:
    """Least-squares fit of Q = theta * log10(beta * R) = theta * log10(R) + theta * log10(beta).

    Returns (theta, beta, rmse). The model is linear in log10(R), so the fit is closed form.
    """
    r = np.asarray(rates_mbps, dtype=float)
    q = np.asarray(quality, dtype=float)
    keep = (r > 0.0) & np.isfinite(r) & np.isfinite(q)
    if keep.sum() < 3:
        raise ValueError("need at least 3 valid (rate > 0, quality) points to fit theta and beta")
    x = np.log10(r[keep])
    slope, intercept = np.polyfit(x, q[keep], 1)
    if slope <= 0.0:
        raise ValueError("fitted theta is not positive: quality does not increase with bitrate")
    theta = float(slope)
    beta = float(10.0 ** (intercept / slope))
    rmse = float(np.sqrt(np.mean((theta * np.log10(beta * r[keep]) - q[keep]) ** 2)))
    return theta, beta, rmse


def fit_by_class(df: pd.DataFrame, rate_col: str, quality_col: str, class_col: str | None) -> Dict[str, Tuple[float, float, float]]:
    groups = df.groupby(class_col) if class_col else [("all", df)]
    return {str(name): fit_theta_beta(g[rate_col].to_numpy(), g[quality_col].to_numpy()) for name, g in groups}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", help="CSV with bitrate and quality measurements")
    parser.add_argument("--rate-col", default="rate_mbps")
    parser.add_argument("--quality-col", default="quality")
    parser.add_argument("--class-col", default=None, help="Column naming the content class (one fit per class)")
    parser.add_argument("--json", default=None, help="Write the fits to this JSON file, loadable by the simulator")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    fits = fit_by_class(df, args.rate_col, args.quality_col, args.class_col)
    print("VIDEO_COMPLEXITY_PROFILES = {")
    for name, (theta, beta, rmse) in fits.items():
        print(f'    "{name}": ({theta:.3f}, {beta:.1f}),  # RMSE {rmse:.4f}')
    print("}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({n: {"theta": th, "beta": bt, "rmse": rm} for n, (th, bt, rm) in fits.items()}, fh, indent=2)
        print(f"Saved -> {args.json}\nUse it with: set UAV_VIDEO_PROFILES={args.json}  (then run main.py as usual)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
