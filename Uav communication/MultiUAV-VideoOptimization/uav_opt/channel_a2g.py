"""3GPP LAWN Air-to-Ground Channel, 3D Mobility & Delayed CQI Simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import numpy as np

from uav_opt.config import SimConfig
from uav_opt.tables import CQI_SINR_THRESHOLDS, DISTANCES_M
from uav_opt.video import assign_uav_video_classes, build_content_profiles


@dataclass
class ChannelEpisode:
    """Container for one complete TTI-by-TTI multi-UAV wireless trace."""

    cqi_true: np.ndarray        # (T, K, N) true instantaneous CQI [1..15]
    cqi_obs: np.ndarray         # (T, K, N) delayed + noisy reported CQI [1..15]
    sinr_db: np.ndarray         # (T, K) instantaneous mean SINR (dB)
    pl_db: np.ndarray           # (T, K) instantaneous air-to-ground path loss (dB)
    p_los: np.ndarray           # (T, K) elevation-dependent LoS probability
    positions: np.ndarray       # (T, K, 3) 3D UAV coordinates (x, y, z) in meters
    distances_2d: np.ndarray    # (T, K) horizontal distance to BS (m)
    elev_rad: np.ndarray        # (T, K) elevation angle to BS (radians)
    theta_k: np.ndarray         # (K,) per-UAV video quality scale parameter (TRUE value at t = 0)
    beta_k: np.ndarray          # (K,) per-UAV video quality inside-log multiplier (TRUE value at t = 0)
    video_classes: List[str]    # (K,) complexity class name per UAV (at t = 0)
    cqi_delay: int              # Applied CQI reporting delay (TTIs)
    theta_tk: Optional[np.ndarray] = None   # (T, K) TRUE per-TTI theta (time-varying content); None = static theta_k
    beta_tk: Optional[np.ndarray] = None    # (T, K) TRUE per-TTI beta; None = static beta_k

    def true_profiles(self) -> Tuple[np.ndarray, np.ndarray]:
        """TRUE (theta, beta) of the underlying quality model as (T, K) arrays. Quality metrics always use these."""
        T = self.cqi_obs.shape[0]
        th = self.theta_tk if self.theta_tk is not None else np.broadcast_to(self.theta_k[None, :], (T, len(self.theta_k)))
        bt = self.beta_tk if self.beta_tk is not None else np.broadcast_to(self.beta_k[None, :], (T, len(self.beta_k)))
        return th, bt

    def true_at(self, t: int) -> Tuple[np.ndarray, np.ndarray]:
        """TRUE (theta, beta) at TTI t. The quality of every window ending at t is scored with this row."""
        if self.theta_tk is None or self.beta_tk is None:
            return self.theta_k, self.beta_k
        return self.theta_tk[t], self.beta_tk[t]

    def visible_profiles(
        self, t: int, content_aware: bool, theta_base: float = 0.976, beta_base: float = 143.2, delay: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(theta, beta) vectors the SCHEDULER may use at TTI t (C4).

        Content-aware: the true class profile as of t - delay (the encoder reports its scene class, possibly late).
        Content-unaware: the generic base-paper (theta, beta) for every UAV. Quality is always scored with the true profile.
        """
        K = len(self.theta_k)
        if not content_aware:
            return np.full(K, theta_base, dtype=float), np.full(K, beta_base, dtype=float)
        th, bt = self.true_profiles()
        ts = max(0, t - int(delay))
        return th[ts], bt[ts]


class LAWNChannelSimulator:
    """3GPP TR 36.777 / TR 38.901 UMa-AV style air-to-ground channel with 3D mobility."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg

    def generate(
        self,
        K: Optional[int] = None,
        N: Optional[int] = None,
        T: Optional[int] = None,
        seed: int = 42,
        cqi_delay_ttis: Optional[int] = None,
        cqi_est_error_std: Optional[float] = None,
        content_aware: Optional[bool] = None,
    ) -> ChannelEpisode:
        """Simulate T TTIs of 3D UAV mobility, LoS/NLoS fading, and delayed CQI reporting.

        The episode stores the TRUE video-quality profiles (`cfg.content_hetero`, `cfg.content_dynamic`). Whether the
        scheduler may use them is decided by `cfg.content_aware` inside `evaluate_scheduler` and the learners.
        `content_aware=False` here is the legacy switch for a homogeneous world (all UAVs Medium), kept for old callers.
        """
        K = self.cfg.num_uavs if K is None else K
        N = self.cfg.total_rbs if N is None else N
        T = self.cfg.eval_steps if T is None else T
        delay = self.cfg.cqi_delay_ttis if cqi_delay_ttis is None else cqi_delay_ttis
        est_std = self.cfg.cqi_est_error_std if cqi_est_error_std is None else cqi_est_error_std
        homogeneous_world = content_aware is False

        rng = np.random.default_rng(seed)

        base_radii = np.array([DISTANCES_M[min(3, (k * 4) // K)] for k in range(K)], dtype=float)
        base_angles = np.array([(2.0 * np.pi * k) / K for k in range(K)], dtype=float)
        base_alt = self.cfg.altitude_mean_m + rng.uniform(
            -self.cfg.altitude_jitter_m, self.cfg.altitude_jitter_m, size=K
        )
        omega_orb = (self.cfg.uav_speed_mps / np.maximum(base_radii, 50.0)) * rng.choice([-1.0, 1.0], size=K)
        phase_r = rng.uniform(0.0, 2.0 * np.pi, size=K)
        phase_z = rng.uniform(0.0, 2.0 * np.pi, size=K)

        noise_rb_dbm = -174.0 + 10.0 * np.log10(self.cfg.rb_bandwidth_mhz * 1e6) + self.cfg.noise_figure_db

        wavelength_m = 3e8 / (self.cfg.carrier_freq_ghz * 1e9)
        f_doppler = self.cfg.uav_speed_mps / wavelength_m
        rho_fast = float(np.clip(math.cos(2.0 * math.pi * f_doppler * (self.cfg.tti_duration_ms * 1e-3) * 0.25), 0.70, 0.96))
        rho_shadow = 0.92

        positions = np.zeros((T, K, 3), dtype=float)
        distances_2d = np.zeros((T, K), dtype=float)
        elev_rad = np.zeros((T, K), dtype=float)
        p_los = np.zeros((T, K), dtype=float)
        pl_db = np.zeros((T, K), dtype=float)
        sinr_db = np.zeros((T, K), dtype=float)
        cqi_true = np.zeros((T, K, N), dtype=int)

        shadow_db = rng.normal(0.0, 2.0, size=K)
        h_real = rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(K, N))
        h_imag = rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(K, N))
        kernel = np.array([0.2, 0.6, 0.2], dtype=float)

        fc_ghz = self.cfg.carrier_freq_ghz
        dt_s = self.cfg.tti_duration_ms * 1e-3
        dt_mob_s = dt_s * max(self.cfg.mobility_time_scale, 1.0)
        mob_mode = self.cfg.mobility_mode

        # Initial 3D coordinates & waypoint targets for waypoint mobility mode
        x_cur = base_radii * np.cos(base_angles)
        y_cur = base_radii * np.sin(base_angles)
        z_cur = base_alt.copy()
        wp_r = np.clip(base_radii + rng.uniform(-180.0, 180.0, size=K), 200.0, 1750.0)
        wp_a = base_angles + rng.uniform(-0.8, 0.8, size=K)
        wp_x = wp_r * np.cos(wp_a)
        wp_y = wp_r * np.sin(wp_a)
        wp_z = np.clip(self.cfg.altitude_mean_m + rng.uniform(-self.cfg.altitude_jitter_m, self.cfg.altitude_jitter_m, size=K), 50.0, 150.0)
        step_dist = self.cfg.uav_speed_mps * dt_mob_s

        # Reference per-RB Tx power when uplink power cap is active
        p_rb_nom_dbm = (
            self.cfg.tx_power_dbm - 10.0 * math.log10(max(self.cfg.power_ref_rbs, 1.0))
            if self.cfg.uplink_power_cap
            else self.cfg.tx_power_dbm - 4.0
        )

        for t in range(T):
            time_mob_s = t * dt_mob_s
            if mob_mode == "waypoint":
                dx = wp_x - x_cur
                dy = wp_y - y_cur
                dz = wp_z - z_cur
                dist_wp = np.sqrt(dx**2 + dy**2 + dz**2)
                arrived = dist_wp <= max(step_dist, 1.0)
                if np.any(arrived):
                    n_arr = int(np.sum(arrived))
                    new_r = np.clip(base_radii[arrived] + rng.uniform(-200.0, 200.0, size=n_arr), 200.0, 1750.0)
                    new_a = base_angles[arrived] + rng.uniform(-1.0, 1.0, size=n_arr)
                    wp_x[arrived] = new_r * np.cos(new_a)
                    wp_y[arrived] = new_r * np.sin(new_a)
                    wp_z[arrived] = np.clip(
                        self.cfg.altitude_mean_m + rng.uniform(-self.cfg.altitude_jitter_m, self.cfg.altitude_jitter_m, size=n_arr),
                        50.0, 150.0,
                    )
                    dx = wp_x - x_cur
                    dy = wp_y - y_cur
                    dz = wp_z - z_cur
                    dist_wp = np.sqrt(dx**2 + dy**2 + dz**2)
                inv_d = np.where(dist_wp > 1e-6, step_dist / dist_wp, 0.0)
                x_cur = x_cur + dx * inv_d
                y_cur = y_cur + dy * inv_d
                z_cur = np.clip(z_cur + dz * inv_d, 50.0, 150.0)
                x_t, y_t, z_t = x_cur, y_cur, z_cur
                r_t = np.sqrt(x_t**2 + y_t**2)
            else:
                r_t = base_radii + 25.0 * np.sin(0.5 * time_mob_s + phase_r)
                ang_t = base_angles + omega_orb * time_mob_s
                z_t = np.clip(base_alt + 8.0 * np.sin(0.8 * time_mob_s + phase_z), 50.0, 150.0)
                x_t = r_t * np.cos(ang_t)
                y_t = r_t * np.sin(ang_t)

            positions[t, :, 0] = x_t
            positions[t, :, 1] = y_t
            positions[t, :, 2] = z_t
            distances_2d[t] = r_t
            d_3d = np.sqrt(r_t**2 + z_t**2)
            elev = np.arctan2(z_t, np.maximum(r_t, 1.0))
            elev_rad[t] = elev
            elev_deg = np.degrees(elev)

            p_los_t = 1.0 / (1.0 + 9.61 * np.exp(-0.16 * (elev_deg - 9.61)))
            p_los[t] = p_los_t

            pl_los = 28.0 + 22.0 * np.log10(np.maximum(d_3d, 1.0)) + 20.0 * np.log10(fc_ghz)
            pl_nlos = 32.4 + 30.0 * np.log10(np.maximum(d_3d, 1.0)) + 20.0 * np.log10(fc_ghz)
            pl_t = p_los_t * pl_los + (1.0 - p_los_t) * pl_nlos
            pl_db[t] = pl_t

            shadow_std = p_los_t * 2.0 + (1.0 - p_los_t) * 4.0
            shadow_db = rho_shadow * shadow_db + math.sqrt(1.0 - rho_shadow**2) * rng.normal(0.0, shadow_std)

            innov_scale = math.sqrt((1.0 - rho_fast**2) / 2.0)
            h_real = rho_fast * h_real + innov_scale * rng.normal(0.0, 1.0, size=(K, N))
            h_imag = rho_fast * h_imag + innov_scale * rng.normal(0.0, 1.0, size=(K, N))

            if N >= 3:
                h_r_sm = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, h_real)
                h_i_sm = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, h_imag)
            else:
                h_r_sm, h_i_sm = h_real, h_imag

            k_rice = p_los_t[:, None] * 2.5
            h_power = (math.sqrt(1.0) * (np.sqrt(k_rice / (k_rice + 1.0)) + np.sqrt(1.0 / (k_rice + 1.0)) * h_r_sm)) ** 2 + (
                np.sqrt(1.0 / (k_rice + 1.0)) * h_i_sm
            ) ** 2
            fading_db = 10.0 * np.log10(np.maximum(h_power, 1e-4))

            rx_power_rb_dbm = p_rb_nom_dbm - pl_t[:, None] - shadow_db[:, None] + fading_db
            sinr_rb_db = rx_power_rb_dbm - noise_rb_dbm
            sinr_db[t] = np.mean(sinr_rb_db, axis=1)

            q_raw = 1 + np.searchsorted(CQI_SINR_THRESHOLDS, sinr_rb_db, side="right")
            cqi_true[t] = np.clip(q_raw, 1, 15)

        cqi_obs = np.zeros_like(cqi_true)
        for t in range(T):
            src_t = max(0, t - delay)
            if est_std > 0.0:
                noise = np.rint(rng.normal(0.0, est_std, size=(K, N))).astype(int)
            else:
                noise = 0
            cqi_obs[t] = np.clip(cqi_true[src_t] + noise, 1, 15)

        hetero = 0.0 if homogeneous_world else float(self.cfg.content_hetero)
        theta_tk, beta_tk, video_classes = build_content_profiles(
            K, T, hetero=hetero, dynamic=bool(self.cfg.content_dynamic and not homogeneous_world),
            dwell_ttis=self.cfg.content_dwell_ttis, seed=seed,
        )
        theta_k, beta_k = theta_tk[0].copy(), beta_tk[0].copy()
        return ChannelEpisode(
            cqi_true=cqi_true,
            cqi_obs=cqi_obs,
            sinr_db=sinr_db,
            pl_db=pl_db,
            p_los=p_los,
            positions=positions,
            distances_2d=distances_2d,
            elev_rad=elev_rad,
            theta_k=theta_k,
            beta_k=beta_k,
            video_classes=video_classes,
            cqi_delay=delay,
            theta_tk=theta_tk,
            beta_tk=beta_tk,
        )
