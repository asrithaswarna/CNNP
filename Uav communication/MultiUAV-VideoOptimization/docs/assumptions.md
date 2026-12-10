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
  - **Sensitivity (measured, `python -m uav_opt.experiments.sensitivity floor --scenario paper`, 5 seeds, K=20)**: plain PF is strongly floor-dependent (quality 33.7 / 35.0 / 37.1 / 39.2 / 41.2 / 42.2 for floors 0.01 / 0.03 / 0.06 / 0.12 / 0.25 / 0.50), and PF < RR (36.6) for floors <= 0.03. PF + C3 is almost flat (44.0 - 44.3) and RR + C3 does not use the floor (42.8). The repair gain over PF therefore ranges from +2.1 (floor 0.5) to +10.3 (floor 0.01); at the default 0.12 it is +4.8. Report the gain together with the floor.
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

## 4. HARQ model (`uav_opt/link.py: HARQTracker`)
- A first transmission fails with probability BLER. A failed packet is retried after `harq_rtt_ttis = 4` TTIs with a Chase-combining BLER of `BLER * 0.5^retx`, up to `harq_max_retx = 3` retransmissions, then dropped.
- **Retransmissions consume no resource blocks and do not reduce other UAVs' rates.** Recovery is a delay, not a rate cost. "HARQ on" is therefore optimistic for quality, and the latency and buffer statistics are the only visible cost.
- **Measured effect** (`python -m uav_opt.experiments.sensitivity harq`, A2G, 5 seeds, K=20): turning HARQ off (failed packets lost) lowers quality by about 1.1 to 1.4 points for every scheduler (PF 30.9 -> 30.3, RR 32.9 -> 31.6, PF+C3 40.4 -> 39.3, RR+C3 40.6 -> 39.3). The repair gain is unchanged: RR +7.8 and PF +9.0 with HARQ off, versus +7.7 and +9.5 with HARQ on. Report both settings.

## 5. Bitrate-switch metric
- `switches_per_sec` counts changes of the nominal per-TTI rate and is dominated by channel fluctuation (260 - 740 per UAV per second), which a real encoder would never follow.
- `switches_per_sec_seg` is the realistic metric: the per-UAV nominal rate is averaged over `switch_segment_ttis = 50` TTIs, floored to the bitrate ladder, and a switch is a change between consecutive segments. On the A2G channel this is about 8 - 12 switches per UAV per second for all schedulers. Prefer this metric in the paper.
- Bitrate hysteresis (`--hysteresis 0.5`) was tested and rejected: it lowered quality by 0.5 to 0.6 points and cut per-TTI switching by only 10 to 19 percent.

## 6. DP / Lagrangian bounds (`uav_opt/inner_c3.py`)
- `inner_layer_dp_mckp` and `inner_layer_lagrangian_bound` ignore link errors, and the DP also ignores that an RB can serve only one UAV. They are **upper bounds**, valid only on the error-free paper channel, not achievable optima.
- Gap analysis: `python -m uav_opt.experiments.sensitivity gap` (K=6, N=18). On this small instance the repair closes only about 10 percent of the gap between the greedy allocation and the DP bound (the bound is loose), so do not describe the repair as near-optimal.
