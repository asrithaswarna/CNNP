# Unspecified Base-Paper Details & Implementation Assumptions

This document records every parameter or modeling detail not fully specified in:
> Z. Mao, W. Wu, and X. Shen, *"Learning-Based Radio Resource Management and Bitrate Adaptation for Multi-UAV Video Surveillance over Low-Altitude Wireless Networks,"* IEEE JSTSP, 2026.

## 1. CQI Random-Walk Channel (`uav_opt/channel_paper.py`)
- **Paper equation (Eq. 2)**: `q_{t,k,n} = clip(q_{t-1,k,n} + dq_{t-1,k,n} + dq_{t,k}, q_min, q_max(d))`.
- **Distance-dependent `q_max(d)`**:
  - Table II lists `q_max = {15, 12, 10, 8, 7}` for `{200, 300, 500, 1000, 1200} m`, whereas Section VI.A & Fig. 6 place the 4 UAV groups at `{400, 800, 1200, 1600} m` (and Table III has a column header `1000 m` for the third ring).
  - **Our choice (`SimConfig.paper_qmax_by_ring`)**: `(15, 11, 8, 5)` for `(400, 800, 1200, 1600) m`, with `q_min = 1`. Both are configurable in `SimConfig`.
- **Random-walk increment distributions**:
  - Not specified numerically in the paper.
  - **Our choice**: symmetric zero-mean steps in `{-1, 0, +1}` with `P(dq_per_RB) = (0.25, 0.50, 0.25)` and `P(dq_common) = (0.20, 0.60, 0.20)`, configurable via `paper_dq_rb_probs` and `paper_dq_common_probs`.
- **Initialization**: `q_0` is sampled uniformly in `[q_min, q_max(d)]` per UAV and RB.
- **Error-free link**: `cqi_obs = cqi_true`, zero feedback delay, zero estimation noise, zero BLER.

## 2. Video Quality Formula (`uav_opt/video.py`)
- `Q_{t,k} = max(theta * log10(beta * R_bar^V_{t,k}), 0)` with `theta = 0.976`, `beta = 143.2` for all UAVs (`content_aware = False`), `T_0 = 10` TTIs, base-10 logarithm (`np.log10`).
- **Floor on `R_bar` (`rbar_floor = 0.12` Mbps)**:
  - Needed to avoid division by zero in `w_k = R_bar_k^(-alpha_t)` when a UAV has received 0 bitrate over the last `T_0` TTIs.
  - Note: Using a very small floor (e.g., `0.01` Mbps) causes single-TTI winner-take-all RB hogging under `alpha = 1.0` (PF), because one starved UAV receives `w = 100` across all `N = 52` RBs in one TTI, hits the `10 Mbps` bitrate cap, and starves the remaining 19 UAVs — which makes PF score below Round Robin. Setting `rbar_floor = 0.12` prevents this artifact and preserves `PF > RR > Best-CQI`.

## 3. Outer-Layer DQN (`uav_opt/agents/dqn.py`)
- **Paper-specified**: State `S_t = {R_{t-1}, R^MCS_{t-1}, A_{t-1}}` (Eq. 22), 2 hidden layers of `256` units (`ReLU`), `lr = 1e-3`, `gamma = 0.95`, target network, replay buffer, epsilon-greedy, reward `R_t = Q_t(alpha_t) - Q_t(alpha_0 = 1.0)`, `2000` episodes x `2000` TTIs.
- **Unspecified choices**:
  - **Action space (`dqn_alpha_grid`)**: `(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)` (`alpha_max = 2.0`).
  - **State padding**: `R^MCS_{t-1}` is zero-padded to `max_uavs = 24` (divided by `10.0` Mbps), so a single trained DQN can be evaluated across `K in {8, 12, 16, 20}` (Fig. 10) without retraining.
  - **Batch size**: `64`.
  - **Replay buffer capacity**: `50,000` transitions; gradient step every `dqn_replay_freq = 32` TTIs; gradient clipping at `10.0`.
  - **Target network sync**: every `200` gradient updates.
  - **Epsilon schedule**: linear decay from `1.0` to `0.05` over `600` episodes (or scaled proportionally when `--fast` / `--episodes` overrides `dqn_episodes`).
