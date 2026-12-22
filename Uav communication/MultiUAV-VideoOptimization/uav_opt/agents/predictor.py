"""Contribution C2: Lightweight LSTM Channel Predictor."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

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


class ChannelPredictorTransformer(nn.Module):
    """Lightweight causal Transformer encoder for CQI prediction (C2)."""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 32, num_heads: int = 4, max_len: int = 32, horizon: int = 1) -> None:
        super().__init__()
        self.horizon = max(1, int(horizon))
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


def _build_predictor_sequences(
    ep: ChannelEpisode,
    history_len: int,
    horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (M,H,5) histories and (M,P) normalized CQI targets.

    Forecast step zero estimates the current true CQI from the delayed report
    available at that TTI; later columns estimate the following TTIs.
    """
    horizon = max(1, int(horizon))
    T, K, _ = ep.cqi_obs.shape
    obs_mean = np.mean(ep.cqi_obs, axis=2) / 15.0        # (T, K)
    obs_std = np.std(ep.cqi_obs, axis=2) / 5.0           # (T, K)
    true_mean = np.mean(ep.cqi_true, axis=2) / 15.0      # (T, K)
    dist_norm = ep.distances_2d / 1600.0                 # (T, K)
    elev_norm = ep.elev_rad / (math.pi / 2.0)            # (T, K)

    seqs: List[np.ndarray] = []
    targets: List[float] = []
    for t in range(history_len, T - horizon + 1):
        delta = obs_mean[t - history_len + 1 : t + 1] - obs_mean[t - history_len : t]
        win_cqi = obs_mean[t - history_len + 1 : t + 1]
        win_std = obs_std[t - history_len + 1 : t + 1]
        win_dst = dist_norm[t - history_len + 1 : t + 1]
        win_elv = elev_norm[t - history_len + 1 : t + 1]
        # Stack per-UAV -> shape (K, H, 5)
        feat = np.stack([win_cqi.T, delta.T, win_std.T, win_dst.T, win_elv.T], axis=-1)
        seqs.append(feat)
        targets.append(true_mean[t : t + horizon].T)
    X = np.concatenate(seqs, axis=0).astype(np.float32)
    y = np.concatenate(targets, axis=0).astype(np.float32)
    return X, y


# Operating conditions the diversified C2 training draws from (speed m/s, altitude m, CQI delay TTIs, CQI noise std)
PRED_TRAIN_SPEEDS = (6.0, 12.0, 20.0)
PRED_TRAIN_ALTS = (80.0, 100.0, 150.0)
PRED_TRAIN_DELAYS = (1, 2, 3)
PRED_TRAIN_NOISES = (0.3, 0.45, 0.7)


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
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train and evaluate the C2 LSTM predictor against Persistence & Moving Average.

    `cfg.predictor_train_diverse` trains across speeds, altitudes, CQI delays and noise levels instead of the single
    default condition. The reported validation stats always use the default condition (a held-out channel seed).
    """
    torch.set_num_threads(1)
    set_global_seed(seed)
    sim = LAWNChannelSimulator(cfg)

    n_train_eps = cfg.predictor_train_episodes if cfg.predictor_train_episodes > 0 else (1 if cfg.lstm_epochs <= 4 else 4)
    xs_tr, ys_tr = [], []
    for e_i, cfg_e in enumerate(_train_episode_cfgs(cfg, n_train_eps, seed)):
        tr_ep = LAWNChannelSimulator(cfg_e).generate(K=cfg.num_uavs, N=cfg.total_rbs, T=180, seed=seed + 10 + e_i)
        x_e, y_e = _build_predictor_sequences(tr_ep, cfg.lstm_history, cfg.predictor_horizon)
        xs_tr.append(x_e)
        ys_tr.append(y_e)
    X_train = np.concatenate(xs_tr, axis=0)
    y_train = np.concatenate(ys_tr, axis=0)
    val_ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=130, seed=seed + 50)
    X_val, y_val = _build_predictor_sequences(val_ep, cfg.lstm_history, cfg.predictor_horizon)

    if cfg.predictor_type == "transformer":
        model: nn.Module = ChannelPredictorTransformer(
            input_dim=5, hidden_dim=cfg.lstm_hidden, horizon=cfg.predictor_horizon
        )
    else:
        model = ChannelPredictorLSTM(input_dim=5, hidden_dim=cfg.lstm_hidden, horizon=cfg.predictor_horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lstm_lr)
    loss_fn = nn.MSELoss()

    X_tr_t = torch.from_numpy(X_train)
    y_tr_t = torch.from_numpy(y_train)
    X_va_t = torch.from_numpy(X_val)

    loss_curve: List[float] = []
    batch_sz = 512
    n_samples = len(X_train)
    for _ in range(cfg.lstm_epochs):
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        batches = 0
        model.train()
        for i in range(0, n_samples, batch_sz):
            idx = perm[i : i + batch_sz]
            if hasattr(model, "forward_with_uncertainty"):
                pred, pred_std = model.forward_with_uncertainty(X_tr_t[idx])
                mse = loss_fn(pred, y_tr_t[idx])
                var = pred_std.pow(2).clamp(min=1e-6)
                nll = 0.5 * torch.mean((pred.detach() - y_tr_t[idx]).pow(2) / var + torch.log(var))
                loss = mse + 0.05 * nll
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
    with torch.no_grad():
        t0 = time.perf_counter()
        val_pred_cqi = model(X_va_t).numpy() * 15.0
        inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_val) / cfg.num_uavs, 1.0)

    val_true_cqi = y_val * 15.0
    last_val_cqi = np.broadcast_to(X_val[:, -1, 0:1] * 15.0, val_true_cqi.shape)
    mov_avg_cqi = np.broadcast_to(np.mean(X_val[:, :, 0], axis=1, keepdims=True) * 15.0, val_true_cqi.shape)

    def _metrics(pred_arr: np.ndarray) -> Tuple[float, float]:
        err = np.abs(pred_arr - val_true_cqi)
        return float(np.mean(err)), float(np.mean(err <= 1.0) * 100.0)

    lstm_mae, lstm_acc1 = _metrics(val_pred_cqi)
    last_mae, last_acc1 = _metrics(last_val_cqi)
    ma_mae, ma_acc1 = _metrics(mov_avg_cqi)

    # Sample trajectory slice for plotting (UAV-20 at 1600m or UAV-01 at 400m)
    K = cfg.num_uavs
    sample_uav = min(K - 1, 10)
    sample_true = np.mean(val_ep.cqi_true[cfg.lstm_history : cfg.lstm_history + 80, sample_uav, :], axis=1)
    sample_obs = np.mean(val_ep.cqi_obs[cfg.lstm_history : cfg.lstm_history + 80, sample_uav, :], axis=1)
    sample_pred = val_pred_cqi[sample_uav :: K][:80]

    stats = {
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
    model: nn.Module,
    ep: ChannelEpisode,
    history_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-TTI, per-UAV forecasts and predicted stds, both with shape (T, K, P) in CQI units.

    Before enough report history is available, forecasts fall back to the latest reported CQI with
    high uncertainty (1.5 CQI units) so downstream scheduling remains conservative.
    """
    T, K, _ = ep.cqi_obs.shape
    horizon = max(1, int(getattr(model, "horizon", 1)))
    obs_mean = np.mean(ep.cqi_obs, axis=2) / 15.0
    obs_std = np.std(ep.cqi_obs, axis=2) / 5.0
    dist_norm = ep.distances_2d / 1600.0
    elev_norm = ep.elev_rad / (math.pi / 2.0)

    observed = np.mean(ep.cqi_obs, axis=2).astype(float)
    forecasts = np.repeat(observed[:, :, None], horizon, axis=2)
    uncertainties = np.full((T, K, horizon), 1.5, dtype=float)
    if T <= history_len:
        return forecasts, uncertainties

    seqs: List[np.ndarray] = []
    for t in range(history_len, T):
        delta = obs_mean[t - history_len + 1 : t + 1] - obs_mean[t - history_len : t]
        feat = np.stack(
            [
                obs_mean[t - history_len + 1 : t + 1].T,
                delta.T,
                obs_std[t - history_len + 1 : t + 1].T,
                dist_norm[t - history_len + 1 : t + 1].T,
                elev_norm[t - history_len + 1 : t + 1].T,
            ],
            axis=-1,
        )
        seqs.append(feat)

    X_all = torch.from_numpy(np.concatenate(seqs, axis=0).astype(np.float32))
    model.eval()
    with torch.no_grad():
        if hasattr(model, "forward_with_uncertainty"):
            p_t, s_t = model.forward_with_uncertainty(X_all)
            preds = p_t.numpy().reshape(T - history_len, K, horizon) * 15.0
            stds = s_t.numpy().reshape(T - history_len, K, horizon) * 15.0
            uncertainties[history_len:] = np.clip(stds, 0.05, 5.0)
        else:
            preds = model(X_all).numpy().reshape(T - history_len, K, horizon) * 15.0
            uncertainties[history_len:] = 0.5
    forecasts[history_len:] = np.clip(preds, 1.0, 15.0)
    return forecasts, uncertainties


def predict_cqi_horizon(
    model: nn.Module,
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


def predict_cqi_sequence(
    model: nn.Module,
    ep: ChannelEpisode,
    history_len: int,
) -> np.ndarray:
    """Return the current-TTI prediction for each UAV (legacy 2-D interface)."""
    return predict_cqi_horizon(model, ep, history_len)[:, :, 0]

def evaluate_predictor_conditions(
    model: nn.Module,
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
    rows: List[Dict[str, Any]] = []
    model.eval()
    for cond in conditions:
        cfg_c = replace(cfg, **cond)
        sim = LAWNChannelSimulator(cfg_c)
        err = {"model": [], "persistence": [], "moving_average": []}
        for s in seeds:
            ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=T, seed=s)
            X, y = _build_predictor_sequences(ep, cfg.lstm_history, horizon)
            with torch.no_grad():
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




# ==============================================================================
# STEP 6: OUTER LAYER DRL AGENTS (BASE PAPER DQN & PROPOSED ATTENTION PPO)
