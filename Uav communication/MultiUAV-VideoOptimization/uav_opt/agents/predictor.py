"""Contribution C2: Delay-Aware Channel Predictor with Adaptive Conformal Calibration (ACI)."""

from __future__ import annotations

from collections import deque
import math
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from uav_opt.channel_a2g import ChannelEpisode, LAWNChannelSimulator
from uav_opt.config import SimConfig, set_global_seed


class ChannelPredictorLSTM(nn.Module):
    """Lightweight residual LSTM predicting true mean CQI correction over delayed reports."""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 32, horizon: int = 1) -> None:
        super().__init__()
        self.horizon = max(1, int(horizon))
        self.input_dim = input_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, self.horizon),
        )
        self.unc_head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, self.horizon),
        )
        # Zero-init final linear layer so every horizon step starts at persistence
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.unc_head[-1].weight)
        nn.init.constant_(self.unc_head[-1].bias, -2.5)

    def forward_with_uncertainty(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # seq shape: (Batch, H, input_dim) -> ((Batch, P) mean CQI, (Batch, P) std) in normalized [0,1] units
        last_obs = seq[:, -1, 0].unsqueeze(-1)
        out, _ = self.lstm(seq)
        feat = out[:, -1, :]
        delta = 0.25 * torch.tanh(self.head(feat))
        mean = torch.clamp(last_obs + delta, 1.0 / 15.0, 1.0)
        std = torch.nn.functional.softplus(self.unc_head(feat)) + 1e-3
        return mean, std

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_with_uncertainty(seq)
        return mean


class ChannelPredictorGRU(nn.Module):
    """Residual GRU predicting multi-horizon CQI + heteroscedastic uncertainty from rich RB quantiles."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 32, horizon: int = 3) -> None:
        super().__init__()
        self.horizon = max(1, int(horizon))
        self.input_dim = input_dim
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.SiLU(),
            nn.Linear(24, self.horizon),
        )
        self.unc_head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.SiLU(),
            nn.Linear(24, self.horizon),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.unc_head[-1].weight)
        nn.init.constant_(self.unc_head[-1].bias, -2.5)

    def forward_with_uncertainty(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        last_obs = seq[:, -1, 0].unsqueeze(-1)
        out, _ = self.gru(seq)
        feat = out[:, -1, :]
        delta = 0.35 * torch.tanh(self.head(feat))
        mean = torch.clamp(last_obs + delta, 1.0 / 15.0, 1.0)
        std = torch.nn.functional.softplus(self.unc_head(feat)) + 1e-3
        return mean, std

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_with_uncertainty(seq)
        return mean


class ChannelPredictorTransformer(nn.Module):
    """Lightweight causal Transformer encoder for CQI prediction (C2)."""

    def __init__(
        self, input_dim: int = 5, hidden_dim: int = 32, num_heads: int = 4, max_len: int = 32, horizon: int = 1
    ) -> None:
        super().__init__()
        self.horizon = max(1, int(horizon))
        self.input_dim = input_dim
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.horizon),
        )
        self.unc_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.horizon),
        )
        nn.init.zeros_(self.unc_head[-1].weight)
        nn.init.constant_(self.unc_head[-1].bias, -2.5)

    def forward_with_uncertainty(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        last_obs = x_seq[:, -1, 0].unsqueeze(-1)
        T_len = x_seq.size(1)
        h = self.proj(x_seq) + self.pos_emb[:, :T_len, :]
        h = self.encoder(h)
        feat = h[:, -1, :]
        delta = 0.25 * torch.tanh(self.head(feat))
        mean = torch.clamp(last_obs + delta, 1.0 / 15.0, 1.0)
        std = torch.nn.functional.softplus(self.unc_head(feat)) + 1e-3
        return mean, std

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_with_uncertainty(x_seq)
        return mean


class ChannelPredictorRidge:
    """Ultra-low-latency closed-form Ridge AR predictor (microseconds per TTI, zero PyTorch overhead).

    Stores per-delay regression weights (fitted on rich AR(H) lag differences + RB spread + geometry)
    and residual std estimates for uncertainty-aware planning.
    """

    def __init__(self, horizon: int = 3, input_dim: int = 8) -> None:
        self.horizon = max(1, int(horizon))
        self.input_dim = input_dim
        self.weights: Optional[np.ndarray] = None
        self.res_std: np.ndarray = np.full(self.horizon, 0.05, dtype=np.float32)

    @staticmethod
    def _design_matrix(X: np.ndarray) -> np.ndarray:
        last = X[:, -1, 0:1]
        om_lags = X[:, :, 0]
        om_diff = om_lags - last
        mean_lags = np.mean(om_lags, axis=1)
        d_col = X[:, -1, 7]
        trend = X[:, -1, 0] - mean_lags
        extra = np.column_stack([
            X[:, -1, 2],
            X[:, -1, 4] - X[:, -1, 3],
            X[:, -1, 5],
            X[:, -1, 6],
            d_col,
            X[:, -1, 0],
            trend,
            d_col * trend,
            d_col * X[:, -1, 5],
            d_col * X[:, -1, 0],
            np.ones(len(X), dtype=np.float32),
        ])
        return np.hstack([om_diff, extra]).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray, lam: float = 0.5) -> None:
        last = X[:, -1, 0:1]
        F = self._design_matrix(X)
        R = (y - last).astype(np.float64)
        F64 = F.astype(np.float64)
        A = F64.T @ F64 + lam * np.eye(F64.shape[1])
        self.weights = np.linalg.solve(A, F64.T @ R).astype(np.float32)
        pred = np.clip(last + F @ self.weights, 1.0 / 15.0, 1.0)
        self.res_std = np.maximum(np.std(pred - y, axis=0), 1e-3).astype(np.float32)

    def predict_np(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.weights is not None
        last = X[:, -1, 0:1]
        F = self._design_matrix(X)
        mean = np.clip(last + F @ self.weights, 1.0 / 15.0, 1.0).astype(np.float32)
        # Scale uncertainty mildly with RB spread and delay
        spread = np.clip(1.0 + 0.8 * X[:, -1, 2:3] + 0.6 * X[:, -1, 7:8], 0.5, 2.5)
        std = (spread * self.res_std[None, :]).astype(np.float32)
        return mean, std

    def eval(self) -> "ChannelPredictorRidge":
        return self

    def parameters(self) -> List[torch.Tensor]:
        return []

    def num_params(self) -> int:
        return 0 if self.weights is None else int(self.weights.size)

    def __call__(self, seq: torch.Tensor) -> torch.Tensor:
        mean, _ = self.predict_np(seq.detach().cpu().numpy())
        return torch.from_numpy(mean)

    def forward_with_uncertainty(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.predict_np(seq.detach().cpu().numpy())
        return torch.from_numpy(mean), torch.from_numpy(std)


class AdaptiveConformalCalibrator:
    """Online Adaptive Conformal Inference (ACI) + Prediction-Residual Trust Scorer (C2).

    Strictly causal: at TTI t, compares the forecast made at t - lag against the newly received
    reported mean CQI at t. Produces:
      - calibrated overshoot quantile `delta_{t,k}` targeting miscoverage `target_miscoverage`
      - per-UAV trust score `T_{t,k} in [0, 1]` flagging anomalous / spoofed CQI jumps.
    """

    def __init__(
        self,
        num_uavs: int,
        target_miscoverage: float = 0.15,
        lr: float = 0.02,
        window: int = 40,
        trust_threshold: float = 3.0,
    ) -> None:
        self.K = num_uavs
        self.target = float(np.clip(target_miscoverage, 0.02, 0.45))
        self.lr = float(lr)
        self.alpha_t = self.target
        self.window = max(5, int(window))
        self.trust_threshold = max(0.5, float(trust_threshold))
        self.buf: Deque[np.ndarray] = deque(maxlen=self.window)
        self.delta = np.zeros(num_uavs, dtype=float)
        self.trust = np.ones(num_uavs, dtype=float)
        self.res_ema = np.zeros(num_uavs, dtype=float)

    def update(self, pred_past: np.ndarray, obs_now: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Update quantile radius and trust score from one newly observed residual pair."""
        raw_res = obs_now - pred_past
        overshoot = np.maximum(-raw_res, 0.0)
        self.buf.append(overshoot)
        err_ind = float(np.mean(overshoot > self.delta))
        self.alpha_t = float(np.clip(self.alpha_t + self.lr * (self.target - err_ind), 0.02, 0.45))
        arr = np.asarray(self.buf, dtype=float)
        q_level = float(np.clip(1.0 - self.alpha_t, 0.50, 0.99))
        self.delta = np.quantile(arr, q_level, axis=0)
        abs_res = np.abs(raw_res)
        self.res_ema = 0.8 * self.res_ema + 0.2 * abs_res
        excess = np.maximum(self.res_ema - self.trust_threshold * 0.5, 0.0)
        self.trust = np.clip(1.0 - excess / self.trust_threshold, 0.2, 1.0)
        return self.delta, self.trust


def _uses_rich_features(model: Any) -> bool:
    return int(getattr(model, "input_dim", 5)) >= 8


def _build_predictor_sequences(
    ep: ChannelEpisode,
    history_len: int,
    horizon: int = 1,
    rich: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (M, H, F) histories and (M, P) normalized CQI targets.

    Forecast step zero estimates the current true CQI from the delayed report
    available at that TTI; later columns estimate the following TTIs.
    """
    horizon = max(1, int(horizon))
    T, K, _ = ep.cqi_obs.shape
    obs_f = ep.cqi_obs.astype(np.float32)
    obs_mean = np.mean(obs_f, axis=2) / 15.0        # (T, K)
    obs_std = np.std(obs_f, axis=2) / 5.0           # (T, K)
    true_mean = np.mean(ep.cqi_true, axis=2) / 15.0 # (T, K)
    dist_norm = (ep.distances_2d / 1600.0).astype(np.float32)
    elev_norm = (ep.elev_rad / (math.pi / 2.0)).astype(np.float32)

    if rich:
        obs_p25 = np.percentile(obs_f, 25, axis=2) / 15.0
        obs_p75 = np.percentile(obs_f, 75, axis=2) / 15.0
        d_feat = np.full((T, K), float(ep.cqi_delay) / 6.0, dtype=np.float32)

    seqs: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    for t in range(history_len, T - horizon + 1):
        sl = slice(t - history_len + 1, t + 1)
        delta = obs_mean[sl] - obs_mean[t - history_len : t]
        if rich:
            feat = np.stack(
                [obs_mean[sl].T, delta.T, obs_std[sl].T, obs_p25[sl].T, obs_p75[sl].T, dist_norm[sl].T, elev_norm[sl].T, d_feat[sl].T],
                axis=-1,
            )
        else:
            feat = np.stack(
                [obs_mean[sl].T, delta.T, obs_std[sl].T, dist_norm[sl].T, elev_norm[sl].T],
                axis=-1,
            )
        seqs.append(feat)
        targets.append(true_mean[t : t + horizon].T)
    X = np.concatenate(seqs, axis=0).astype(np.float32)
    y = np.concatenate(targets, axis=0).astype(np.float32)
    return X, y


# Operating conditions the diversified C2 training draws from (speed m/s, altitude m, CQI delay TTIs, CQI noise std)
PRED_TRAIN_SPEEDS = (5.0, 12.0, 20.0, 30.0)
PRED_TRAIN_ALTS = (60.0, 100.0, 140.0)
PRED_TRAIN_DELAYS = (0, 1, 2, 3, 4, 6)
PRED_TRAIN_NOISES = (0.0, 0.25, 0.45, 0.75)


def _train_episode_cfgs(cfg: SimConfig, n_eps: int, seed: int) -> List[SimConfig]:
    """Per-episode configs: the fixed default, or (cfg.predictor_train_diverse) random operating conditions."""
    if not cfg.predictor_train_diverse:
        return [cfg] * n_eps
    from dataclasses import replace

    rng = np.random.default_rng(seed + 31337)
    return [
        replace(
            cfg,
            uav_speed_mps=float(rng.choice(PRED_TRAIN_SPEEDS)),
            altitude_mean_m=float(rng.choice(PRED_TRAIN_ALTS)),
            cqi_delay_ttis=int(rng.choice(PRED_TRAIN_DELAYS)),
            cqi_est_error_std=float(rng.choice(PRED_TRAIN_NOISES)),
        )
        for _ in range(n_eps)
    ]


def train_cqi_predictor(
    cfg: SimConfig,
    seed: int = 42,
) -> Tuple[Any, Dict[str, Any]]:
    """Train and evaluate the C2 channel predictor against Persistence & Moving Average.

    Supports `predictor_type` in {"gru", "ridge", "lstm", "transformer"}.
    `cfg.predictor_train_diverse` trains across speeds, altitudes, CQI delays and noise levels instead of the single
    default condition. Validation stats always use a held-out default-condition episode.
    """
    torch.set_num_threads(1)
    set_global_seed(seed)
    sim = LAWNChannelSimulator(cfg)
    ptype = cfg.predictor_type.lower()
    use_rich = ptype in ("gru", "ridge", "lstm", "transformer")

    if cfg.predictor_train_episodes > 0:
        n_train_eps = cfg.predictor_train_episodes
    elif cfg.lstm_epochs <= 4:
        n_train_eps = 1
    elif use_rich and cfg.predictor_train_diverse:
        n_train_eps = 16
    else:
        n_train_eps = 4

    xs_tr, ys_tr = [], []
    for e_i, cfg_e in enumerate(_train_episode_cfgs(cfg, n_train_eps, seed)):
        tr_ep = LAWNChannelSimulator(cfg_e).generate(K=cfg.num_uavs, N=cfg.total_rbs, T=180, seed=seed + 10 + e_i)
        x_e, y_e = _build_predictor_sequences(tr_ep, cfg.lstm_history, cfg.predictor_horizon, rich=use_rich)
        xs_tr.append(x_e)
        ys_tr.append(y_e)
    X_train = np.concatenate(xs_tr, axis=0)
    y_train = np.concatenate(ys_tr, axis=0)
    val_ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=130, seed=seed + 100050)
    X_val, y_val = _build_predictor_sequences(val_ep, cfg.lstm_history, cfg.predictor_horizon, rich=use_rich)

    loss_curve: List[float] = []
    if ptype == "ridge":
        model: Any = ChannelPredictorRidge(horizon=cfg.predictor_horizon, input_dim=8)
        model.fit(X_train, y_train, lam=0.5)
        t0 = time.perf_counter()
        val_pred_norm, _ = model.predict_np(X_val)
        inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_val) / cfg.num_uavs, 1.0)
        val_pred_cqi = val_pred_norm * 15.0
        loss_curve = [float(np.mean((val_pred_norm - y_val) ** 2))]
    else:
        if ptype == "transformer":
            model = ChannelPredictorTransformer(
                input_dim=8, hidden_dim=cfg.lstm_hidden, horizon=cfg.predictor_horizon
            )
            epochs = cfg.lstm_epochs
            batch_sz = 512
        elif ptype == "gru":
            model = ChannelPredictorGRU(
                input_dim=8, hidden_dim=cfg.lstm_hidden, horizon=cfg.predictor_horizon
            )
            epochs = min(cfg.lstm_epochs, 12) if n_train_eps >= 12 else cfg.lstm_epochs
            batch_sz = 1024
        else:
            model = ChannelPredictorLSTM(input_dim=8, hidden_dim=cfg.lstm_hidden, horizon=cfg.predictor_horizon)
            epochs = cfg.lstm_epochs
            batch_sz = 512

        lr = max(cfg.lstm_lr, 4e-3) if ptype == "gru" else cfg.lstm_lr
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4) if ptype == "gru" else torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        X_tr_t = torch.from_numpy(X_train)
        y_tr_t = torch.from_numpy(y_train)
        X_va_t = torch.from_numpy(X_val)

        n_samples = len(X_train)
        for _ in range(epochs):
            perm = torch.randperm(n_samples)
            ep_loss = 0.0
            batches = 0
            model.train()
            for i in range(0, n_samples, batch_sz):
                idx = perm[i : i + batch_sz]
                if hasattr(model, "forward_with_uncertainty"):
                    pred, pred_std = model.forward_with_uncertainty(X_tr_t[idx])
                    if ptype == "gru":
                        base_loss = nn.functional.smooth_l1_loss(pred, y_tr_t[idx], beta=0.04)
                    else:
                        base_loss = loss_fn(pred, y_tr_t[idx])
                    var = pred_std.pow(2).clamp(min=1e-6)
                    nll = 0.5 * torch.mean((pred.detach() - y_tr_t[idx]).pow(2) / var + torch.log(var))
                    loss = base_loss + 0.05 * nll
                else:
                    pred = model(X_tr_t[idx])
                    loss = loss_fn(pred, y_tr_t[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                ep_loss += float(loss.item())
                batches += 1
            loss_curve.append(ep_loss / max(batches, 1))

        model.eval()
        with torch.inference_mode():
            t0 = time.perf_counter()
            val_pred_cqi = model(X_va_t).numpy() * 15.0
            inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_val) / cfg.num_uavs, 1.0)

    # Fit forecast shrinkage on a separate episode. A residual forecast can be
    # noisy at short delays, so retain only the fraction supported by calibration.
    cal_ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=130, seed=seed + 50)
    X_cal, y_cal = _build_predictor_sequences(cal_ep, cfg.lstm_history, cfg.predictor_horizon, rich=use_rich)
    if isinstance(model, ChannelPredictorRidge):
        cal_pred, cal_std = model.predict_np(X_cal)
    else:
        with torch.inference_mode():
            cp, cs = model.forward_with_uncertainty(torch.from_numpy(X_cal))
            cal_pred, cal_std = cp.numpy(), cs.numpy()
    cal_last = X_cal[:, -1, 0:1]
    residual = cal_pred - cal_last
    if cfg.predictor_mae_calibration:
        # An MAE-optimal residual gain is a weighted median of target/residual.
        gains = []
        for h in range(residual.shape[1]):
            r = residual[:, h]
            valid = np.abs(r) > 1e-8
            if not np.any(valid):
                gains.append(0.0)
                continue
            ratios = (y_cal - cal_last)[valid, h] / r[valid]
            weights = np.abs(r[valid])
            order = np.argsort(ratios)
            pos = np.searchsorted(np.cumsum(weights[order]), 0.5 * weights.sum())
            gains.append(float(np.clip(ratios[order[min(pos, len(order) - 1)]], 0.0, 1.0)))
        model.forecast_gain = np.asarray(gains, dtype=np.float32)
        if cfg.predictor_guarded_calibration:
            guard_ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=130, seed=seed + 60)
            X_guard, y_guard = _build_predictor_sequences(guard_ep, cfg.lstm_history, cfg.predictor_horizon, rich=use_rich)
            if isinstance(model, ChannelPredictorRidge):
                guard_pred, _ = model.predict_np(X_guard)
            else:
                with torch.inference_mode():
                    guard_pred = model(torch.from_numpy(X_guard)).numpy()
            guard_last = X_guard[:, -1, 0:1]
            guarded = guard_last + model.forecast_gain * (guard_pred - guard_last)
            # Retain a horizon's correction only when it beats persistence
            # on a separate episode. Evaluation episodes are never used here.
            useful = np.mean(np.abs(guarded - y_guard), axis=0) < np.mean(np.abs(guard_last - y_guard), axis=0)
            model.forecast_gain = np.where(useful, model.forecast_gain, 0.0).astype(np.float32)
        calibrated = cal_last + model.forecast_gain * residual
        standardized = (y_cal - calibrated) / np.maximum(cal_std, 1e-6)
        model.uncertainty_scale = np.clip(np.sqrt(np.mean(standardized ** 2, axis=0)), 0.25, 4.0).astype(np.float32)
    else:
        numerator = np.sum(residual * (y_cal - cal_last), axis=0)
        denominator = np.sum(residual ** 2, axis=0)
        model.forecast_gain = np.clip(numerator / np.maximum(denominator, 1e-12), 0.0, 1.0).astype(np.float32)
    val_last = X_val[:, -1, 0:1] * 15.0
    val_pred_cqi = val_last + model.forecast_gain * (val_pred_cqi - val_last)
    val_true_cqi = y_val * 15.0
    last_val_cqi = np.broadcast_to(X_val[:, -1, 0:1] * 15.0, val_true_cqi.shape)
    mov_avg_cqi = np.broadcast_to(np.mean(X_val[:, :, 0], axis=1, keepdims=True) * 15.0, val_true_cqi.shape)

    def _metrics(pred_arr: np.ndarray) -> Tuple[float, float]:
        err = np.abs(pred_arr - val_true_cqi)
        return float(np.mean(err)), float(np.mean(err <= 1.0) * 100.0)

    lstm_mae, lstm_acc1 = _metrics(val_pred_cqi)
    last_mae, last_acc1 = _metrics(last_val_cqi)
    ma_mae, ma_acc1 = _metrics(mov_avg_cqi)

    # Sample trajectory slice for plotting
    K = cfg.num_uavs
    sample_uav = min(K - 1, 10)
    sample_true = np.mean(val_ep.cqi_true[cfg.lstm_history : cfg.lstm_history + 80, sample_uav, :], axis=1)
    sample_obs = np.mean(val_ep.cqi_obs[cfg.lstm_history : cfg.lstm_history + 80, sample_uav, :], axis=1)
    sample_pred = val_pred_cqi[sample_uav :: K][:80]

    stats = {
        "predictor_type": ptype,
        "forecast_gain": model.forecast_gain.tolist(),
        "loss_curve": loss_curve,
        "lstm_mae": round(lstm_mae, 4),
        "lstm_acc_1cqi": round(lstm_acc1, 2),
        "persistence_mae": round(last_mae, 4),
        "persistence_acc_1cqi": round(last_acc1, 2),
        "movavg_mae": round(ma_mae, 4),
        "movavg_acc_1cqi": round(ma_acc1, 2),
        "horizon_mae": np.mean(np.abs(val_pred_cqi - val_true_cqi), axis=0).round(4).tolist(),
        "horizon_acc_1cqi": (np.mean(np.abs(val_pred_cqi - val_true_cqi) <= 1.0, axis=0) * 100.0).round(2).tolist(),
        "inference_ms_per_tti": round(inf_ms, 4),
        "sample_true": sample_true,
        "sample_obs": sample_obs,
        "sample_pred": sample_pred,
    }
    return model, stats


def predict_cqi_with_uncertainty(
    model: Any,
    ep: ChannelEpisode,
    history_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-TTI, per-UAV forecasts and predicted stds, both with shape (T, K, P) in CQI units.

    Before enough report history is available, forecasts fall back to the latest reported CQI with
    high uncertainty (1.5 CQI units) so downstream scheduling remains conservative.
    """
    T, K, _ = ep.cqi_obs.shape
    horizon = max(1, int(getattr(model, "horizon", 1)))
    rich = _uses_rich_features(model)
    obs_f = ep.cqi_obs.astype(np.float32)
    obs_mean = np.mean(obs_f, axis=2) / 15.0
    obs_std = np.std(obs_f, axis=2) / 5.0
    dist_norm = (ep.distances_2d / 1600.0).astype(np.float32)
    elev_norm = (ep.elev_rad / (math.pi / 2.0)).astype(np.float32)
    if rich:
        obs_p25 = np.percentile(obs_f, 25, axis=2) / 15.0
        obs_p75 = np.percentile(obs_f, 75, axis=2) / 15.0
        d_feat = np.full((T, K), float(ep.cqi_delay) / 6.0, dtype=np.float32)

    observed = (obs_mean * 15.0).astype(float)
    forecasts = np.repeat(observed[:, :, None], horizon, axis=2)
    uncertainties = np.full((T, K, horizon), 1.5, dtype=float)
    if T <= history_len:
        return forecasts, uncertainties

    seqs: List[np.ndarray] = []
    for t in range(history_len, T):
        sl = slice(t - history_len + 1, t + 1)
        delta = obs_mean[sl] - obs_mean[t - history_len : t]
        if rich:
            feat = np.stack(
                [obs_mean[sl].T, delta.T, obs_std[sl].T, obs_p25[sl].T, obs_p75[sl].T, dist_norm[sl].T, elev_norm[sl].T, d_feat[sl].T],
                axis=-1,
            )
        else:
            feat = np.stack(
                [obs_mean[sl].T, delta.T, obs_std[sl].T, dist_norm[sl].T, elev_norm[sl].T],
                axis=-1,
            )
        seqs.append(feat)

    X_np = np.concatenate(seqs, axis=0).astype(np.float32)
    if isinstance(model, ChannelPredictorRidge):
        p_np, s_np = model.predict_np(X_np)
        raw = np.clip(p_np.reshape(T - history_len, K, horizon) * 15.0, 1.0, 15.0)
        last = observed[history_len:, :, None]
        forecasts[history_len:] = last + getattr(model, "forecast_gain", 1.0) * (raw - last)
        scale = getattr(model, "uncertainty_scale", 1.0)
        uncertainties[history_len:] = np.clip(s_np.reshape(T - history_len, K, horizon) * 15.0 * scale, 0.05, 5.0)
        return forecasts, uncertainties

    X_all = torch.from_numpy(X_np)
    model.eval()
    with torch.inference_mode():
        if hasattr(model, "forward_with_uncertainty"):
            p_t, s_t = model.forward_with_uncertainty(X_all)
            preds = p_t.numpy().reshape(T - history_len, K, horizon) * 15.0
            stds = s_t.numpy().reshape(T - history_len, K, horizon) * 15.0
            uncertainties[history_len:] = np.clip(stds * getattr(model, "uncertainty_scale", 1.0), 0.05, 5.0)
        else:
            preds = model(X_all).numpy().reshape(T - history_len, K, horizon) * 15.0
            uncertainties[history_len:] = 0.5
    raw = np.clip(preds, 1.0, 15.0)
    last = observed[history_len:, :, None]
    forecasts[history_len:] = last + getattr(model, "forecast_gain", 1.0) * (raw - last)
    return forecasts, uncertainties


def predict_cqi_horizon(
    model: Any,
    ep: ChannelEpisode,
    history_len: int,
) -> np.ndarray:
    """Return per-TTI, per-UAV forecasts with shape (T, K, P)."""
    forecasts, _ = predict_cqi_with_uncertainty(model, ep, history_len)
    return forecasts


def effective_cqi_forecast(
    forecasts: np.ndarray,
    uncertainties: Optional[np.ndarray] = None,
    multistep_blend: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine h=0 and h=1..P-1 forecasts into a (T, K) planning CQI and (T, K) uncertainty."""
    h0 = forecasts[:, :, 0]
    if forecasts.shape[2] > 1 and multistep_blend > 0.0:
        future_mean = np.mean(forecasts[:, :, 1:], axis=2)
        blended = (1.0 - multistep_blend) * h0 + multistep_blend * future_mean
    else:
        blended = h0
    std0 = uncertainties[:, :, 0] if uncertainties is not None else np.zeros_like(h0)
    return blended, std0


def calibrate_episode_forecasts(
    pred_cqi: np.ndarray,
    pred_std: np.ndarray,
    ep: ChannelEpisode,
    cfg: SimConfig,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Apply causal online Adaptive Conformal Inference (ACI) over an episode trace.

    Returns (calibrated_std, trust_hist, coverage_pct, mean_trust).
    Strictly causal: at TTI t, updates using only the report received at t vs the forecast from t - lag.
    """
    T, K, _ = ep.cqi_obs.shape
    obs_mean = np.mean(ep.cqi_obs, axis=2).astype(float)
    true_mean = np.mean(ep.cqi_true, axis=2).astype(float)
    lag = max(int(ep.cqi_delay), 1)
    aci = AdaptiveConformalCalibrator(
        num_uavs=K,
        target_miscoverage=cfg.conformal_target_miscoverage,
        lr=cfg.conformal_lr,
        window=cfg.conformal_window,
        trust_threshold=cfg.trust_threshold,
    )
    cal_std = pred_std.copy()
    trust_hist = np.ones((T, K), dtype=float)
    cov_hits: List[float] = []
    start_t = cfg.lstm_history + lag
    warmup = min(cfg.warmup_ttis, max(0, T - 10))
    for t in range(T):
        if t >= start_t:
            delta, trust = aci.update(pred_cqi[t - lag], obs_mean[t])
            cal_std[t] = np.maximum(pred_std[t], delta)
            trust_hist[t] = trust
        if t >= warmup:
            cov_hits.append(float(np.mean((pred_cqi[t] - cal_std[t]) <= true_mean[t] + 1e-6)))
    coverage_pct = float(np.mean(cov_hits) * 100.0) if cov_hits else 0.0
    mean_trust = float(np.mean(trust_hist[warmup:])) if T > warmup else 1.0
    return cal_std, trust_hist, coverage_pct, mean_trust


def predict_cqi_sequence(
    model: Any,
    ep: ChannelEpisode,
    history_len: int,
) -> np.ndarray:
    """Return the current-TTI prediction for each UAV (legacy 2-D interface)."""
    return predict_cqi_horizon(model, ep, history_len)[:, :, 0]


def evaluate_predictor_conditions(
    model: Any,
    cfg: SimConfig,
    conditions: List[Dict[str, Any]],
    seeds: Tuple[int, ...],
    T: int = 200,
) -> List[Dict[str, Any]]:
    """Per-horizon mean-CQI MAE of the model, persistence and moving average under each operating condition.

    `conditions` are dicts of SimConfig overrides (uav_speed_mps, altitude_mean_m, cqi_delay_ttis, cqi_est_error_std).
    Every forecast uses only the reports received up to the forecast TTI (see `_build_predictor_sequences`).
    """
    from dataclasses import replace

    horizon = max(1, int(getattr(model, "horizon", 1)))
    rich = _uses_rich_features(model)
    rows: List[Dict[str, Any]] = []
    model.eval()
    for cond in conditions:
        cfg_c = replace(cfg, **cond)
        sim = LAWNChannelSimulator(cfg_c)
        err = {"model": [], "persistence": [], "moving_average": []}
        for s in seeds:
            ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T, seed=s)
            X, y = _build_predictor_sequences(ep, cfg.lstm_history, horizon, rich=rich)
            if isinstance(model, ChannelPredictorRidge):
                pred = model.predict_np(X)[0] * 15.0
            else:
                with torch.inference_mode():
                    pred = model(torch.from_numpy(X)).numpy() * 15.0
            true = y * 15.0
            last = np.broadcast_to(X[:, -1, 0:1] * 15.0, true.shape)
            ma = np.broadcast_to(np.mean(X[:, :, 0], axis=1, keepdims=True) * 15.0, true.shape)
            err["model"].append(np.abs(pred - true).mean(axis=0))
            err["persistence"].append(np.abs(last - true).mean(axis=0))
            err["moving_average"].append(np.abs(ma - true).mean(axis=0))
        for name, e in err.items():
            per_h = np.mean(e, axis=0)
            row = {**cond, "predictor": name, "mae_mean": float(np.mean(per_h))}
            row.update({f"mae_h{h}": float(per_h[h]) for h in range(horizon)})
            rows.append(row)
    return rows
