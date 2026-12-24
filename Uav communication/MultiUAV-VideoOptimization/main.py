"""Single Unified Entry Point for Multi-UAV Video Communication Simulation & Optimization."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Sequence

from uav_opt.agents import train_attention_ppo, train_base_dqn, train_cqi_predictor, train_offpolicy_agent
from uav_opt.config import SimConfig, save_config_json, set_global_seed
from uav_opt.experiments import (
    run_multi_seed_benchmark,
    run_paper_reproduction,
    run_phase4_evaluation,
    run_scalability_and_ablation,
)
from uav_opt.plots import export_results_csvs, generate_all_figures, generate_paper_figures


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for scenario, phase, and simulation overrides."""
    parser = argparse.ArgumentParser(
        description="Unified Multi-UAV Video Surveillance Simulation (Base Paper + C1-C5 Extensions).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scenario",
        choices=("paper", "a2g"),
        default="a2g",
        help="Channel/link scenario: 'paper' (error-free CQI random walk) or 'a2g' (3GPP LAWN).",
    )
    parser.add_argument(
        "--phase",
        choices=("0", "1", "2", "3", "4", "5", "all"),
        default="all",
        help="Execution phase to run.",
    )
    parser.add_argument("--run-id", type=str, default="", help="Run ID under results/<run_id>/ (auto if empty).")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed.")
    parser.add_argument("--fast", action="store_true", help="Fast smoke-test mode with reduced episodes/steps.")
    parser.add_argument("--num-uavs", type=int, default=20, help="Fleet size K across 4 distance rings.")
    parser.add_argument("--total-rbs", type=int, default=52, help="Total Resource Blocks N (52 = 10 MHz).")
    parser.add_argument("--bandwidth-mhz", type=float, default=10.0, help="System bandwidth in MHz.")
    parser.add_argument("--steps", type=int, default=None, help="TTIs per evaluation episode (1 TTI = 1 ms).")
    parser.add_argument("--episodes", type=int, default=None, help="Training episodes override.")
    parser.add_argument("--training-seeds", type=int, default=None, help="Independent Phase 4 agent-training runs (default: 1 in --fast, otherwise 3).")
    parser.add_argument("--workers", type=int, default=None, help="Phase 4 training processes (default: CPU cores - 2; 1 = sequential).")
    parser.add_argument("--resume", action="store_true", help="Phase 4: save each trained model to <run>/ckpt and skip models already saved there (rerun with the same --run-id after an interruption).")
    parser.add_argument("--cqi-delay", type=int, default=2, help="CQI feedback reporting delay in TTIs (a2g).")
    parser.add_argument("--rr-seed-frac", type=float, default=0.0, help="Share of RBs seeded to the rotating Round-Robin owner before C3 repair in the learned/DQN+C3 policies (0 = off).")
    parser.add_argument("--video-profiles", type=str, default="", help="JSON from fit_video_quality --json with measured per-class (theta, beta); replaces the synthetic defaults.")
    parser.add_argument("--rb-cap-factor", type=float, default=1.5, help="C3 per-UAV RB cap = ceil(factor*N/K) in the inner layer (0 = off; applied to every C3 policy alike).")
    parser.add_argument("--content-hetero", type=float, default=1.0, help="C4 TRUE content heterogeneity (0 = all Medium, 1 = shipped table, 2 = doubled spread).")
    parser.add_argument("--content-dynamic", action="store_true", help="C4 TRUE scene changes over time (each UAV re-draws its content class).")
    parser.add_argument("--content-report-delay", type=int, default=0, help="C4 delay (TTIs) of the content profile as seen by the scheduler.")
    parser.add_argument("--ppo-rich-state", action="store_true", default=True, help="C1 extra per-UAV state features (gap to next level, RBs needed, outage, waste, marginal gain, shortfall).")
    parser.add_argument("--no-ppo-rich-state", dest="ppo_rich_state", action="store_false", help="Disable C1 extra per-UAV state features.")
    parser.add_argument("--ppo-priority-gain", type=float, default=0.5, help="C1 bounded per-UAV priority adjustment gain (0 = alpha-only).")
    parser.add_argument("--ppo-credit", choices=("fleet", "own", "mixed"), default="fleet", help="C1 reward credit assignment across UAVs.")
    # Extension C1-C5 ablation switches
    parser.add_argument("--rl-algo", choices=("ppo", "sac", "td3", "ddpg"), default="ppo", help="C1 continuous-alpha RL algorithm.")
    parser.add_argument("--no-attention", action="store_true", help="C1 ablation: disable self-attention (plain MLP).")
    parser.add_argument("--scalar-alpha", action="store_true", help="C1 baseline: scalar alpha_t instead of per-UAV.")
    parser.add_argument("--predictor-type", choices=("gru", "ridge", "lstm", "transformer"), default="lstm", help="C2 predictor architecture.")
    parser.add_argument("--outer-interval", type=int, default=5, help="C1 two-timescale outer control interval L (TTIs).")
    parser.add_argument("--no-conformal", action="store_true", help="C2 ablation: disable online Adaptive Conformal Inference (ACI) wrapper.")
    parser.add_argument("--no-predictor", action="store_true", help="C2 ablation: disable channel predictor.")
    parser.add_argument("--no-repair", action="store_true", help="C3 ablation: disable bitrate-aware repair.")
    parser.add_argument("--rbg-size", type=int, default=1, help="C3 contiguous RB-group size.")
    parser.add_argument("--dqn-repair-train", action="store_true", help="Also train a DQN with the C3 repair step inside the loop (a2g).")
    parser.add_argument("--hysteresis", type=float, default=0.0, help="C3 bitrate switching hysteresis (Mbps).")
    parser.add_argument("--no-content-aware", action="store_true", help="C4 ablation: disable per-class (theta, beta).")
    parser.add_argument("--no-eesm", action="store_true", help="C5 ablation: disable EESM effective-SINR MCS.")
    parser.add_argument("--no-olla", action="store_true", help="C5 ablation: disable OLLA link adaptation.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Base destination folder for run outputs.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save all Matplotlib figures without opening interactive plot windows.",
    )
    return parser.parse_args(argv)


def print_banner(cfg: SimConfig) -> None:
    """Print environment parameters, physical constraints, and optimization equations."""
    print("=" * 104)
    print(f" MULTI-UAV LAWN VIDEO STREAMING & RRM SIMULATION PIPELINE [scenario={cfg.scenario}]")
    print(" Baseline: Mao et al. (IEEE JSTSP 2026)  |  Proposed Extension: C1-C5")
    print("=" * 104)
    print("Environment & Physical Constraints:")
    print(f"  * Fleet & Spectrum : K={cfg.num_uavs} UAVs (400/800/1200/1600m, h~{cfg.altitude_mean_m:.0f}m) | "
          f"N={cfg.total_rbs} RBs ({cfg.bandwidth_mhz:.1f} MHz, B0={cfg.rb_bandwidth_mhz*1e3:.0f} kHz)")
    if cfg.scenario == "paper":
        print("  * Channel (Paper)  : Error-free CQI random walk | No delay, no noise, no BLER | theta=0.976, beta=143.2")
    else:
        print(f"  * LAWN Channel (C5): 3GPP UMa-AV LoS/NLoS @ {cfg.carrier_freq_ghz:.1f} GHz | Speed={cfg.uav_speed_mps:.1f} m/s | "
              f"CQI Delay={cfg.cqi_delay_ttis} TTIs | BLER Enabled")
    print(f"  * Video Model      : Discrete R^V in {{0.33..{cfg.max_bitrate_mbps:.1f}}} Mbps | T0={cfg.window_size_t0} TTIs | "
          f"content_aware={cfg.content_aware}")
    print("  * Hard Constraints : Sum_k x_{t,k,n} = 1 (OFDMA) | R^MCS <= R^CQI | R^V <= R^MCS | Uniform MCS/UAV")
    print(f"  * DRL Training     : DQN={cfg.dqn_episodes}x{cfg.dqn_episode_steps} | Eval Seeds={len(cfg.eval_seeds)} seeds")
    print("-" * 104)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the unified training, simulation, analysis, and visualization flow."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args(argv)
    if args.num_uavs <= 0 or args.total_rbs <= 0:
        print("Error: num-uavs and total-rbs must be positive.", file=sys.stderr)
        return 1
    if args.training_seeds is not None and args.training_seeds <= 0:
        print("Error: training-seeds must be positive.", file=sys.stderr)
        return 1
    if args.video_profiles:
        import os

        from uav_opt.tables import load_video_profiles

        # The env var is inherited by the spawned Phase 4 worker processes, which re-import tables.py
        os.environ["UAV_VIDEO_PROFILES"] = os.path.abspath(args.video_profiles)
        print(f"Video (theta, beta) profiles: {load_video_profiles(os.environ['UAV_VIDEO_PROFILES'])}")

    t_pipeline_start = time.perf_counter()
    run_id = args.run_id or f"{args.scenario}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_dir = args.output_dir / run_id

    if args.fast:
        dqn_eps, dqn_steps, eval_steps = 10, 100, 100
        ppo_eps = 10
    elif args.scenario == "paper":
        dqn_eps = 2000 if args.episodes is None else args.episodes
        dqn_steps = 2000 if args.steps is None else args.steps
        eval_steps = 1000 if args.steps is None else args.steps
        ppo_eps = 45
    else:
        dqn_eps = (1000 if args.phase == "4" else 45) if args.episodes is None else args.episodes
        ppo_eps = 1500 if args.episodes is None else args.episodes
        dqn_steps = 100
        eval_steps = 300 if args.steps is None else args.steps

    eps_decay = min(600, max(1, int(0.6 * dqn_eps)))

    cfg = SimConfig(
        scenario=args.scenario,
        run_id=run_id,
        master_seed=args.seed,
        num_uavs=args.num_uavs,
        total_rbs=args.total_rbs,
        bandwidth_mhz=args.bandwidth_mhz,
        eval_steps=eval_steps,
        dqn_episodes=dqn_eps,
        dqn_episode_steps=dqn_steps,
        dqn_eps_decay_episodes=eps_decay,
        ppo_episodes=ppo_eps,
        cqi_delay_ttis=0 if args.scenario == "paper" else args.cqi_delay,
        cqi_est_error_std=0.0 if args.scenario == "paper" else 0.45,
        content_aware=False if (args.scenario == "paper" or args.no_content_aware) else True,
        rl_algo=args.rl_algo,
        rr_seed_frac=args.rr_seed_frac,
        rb_cap_factor=args.rb_cap_factor,
        content_hetero=args.content_hetero,
        content_dynamic=args.content_dynamic,
        content_report_delay_ttis=args.content_report_delay,
        ppo_rich_state=args.ppo_rich_state,
        ppo_priority_gain=args.ppo_priority_gain,
        ppo_credit=args.ppo_credit,
        use_attention=not args.no_attention,
        ppo_scalar_alpha=args.scalar_alpha,
        predictor_type=args.predictor_type,
        outer_interval=max(1, args.outer_interval),
        conformal_enabled=not args.no_conformal,
        use_predictor=not args.no_predictor,
        enable_repair=not args.no_repair,
        rbg_size=args.rbg_size,
        bitrate_hysteresis_mbps=args.hysteresis,
        eesm_mcs=not args.no_eesm,
        olla_enabled=not args.no_olla,
    )
    phase4_training_runs = args.training_seeds or (1 if args.fast else 3)
    set_global_seed(cfg.master_seed)
    cfg_path = save_config_json(
        cfg, run_dir,
        extra={"phase": args.phase, "fast": args.fast, "phase4_training_runs": phase4_training_runs},
    )
    print_banner(cfg)
    print(f"  * Run Directory    : {run_dir.resolve()} (config logged to {cfg_path.name})")

    if args.phase == "0":
        print("Phase 0 smoke check complete: package initialized and config logged.")
        return 0

    if args.phase == "4":
        print(f"\n[Phase 4] Evaluation over {phase4_training_runs} independent training runs x {len(cfg.eval_seeds)} channel seeds...")
        p4 = run_phase4_evaluation(
            cfg, output_dir=run_dir, seed=cfg.master_seed, fast=args.fast,
            training_runs=phase4_training_runs, workers=args.workers, resume=args.resume,
        )
        print("\n" + "=" * 104)
        print(f" PHASE 4 MAIN BENCHMARK (95% CI across {phase4_training_runs} training runs; {len(cfg.eval_seeds)} channel seeds/run)")
        print("=" * 104)
        print(p4["main_df"].round(3).to_string(index=False))
        print("\n" + "=" * 104)
        print(f" PHASE 4 ABLATION TABLE ({phase4_training_runs} training runs x {len(cfg.eval_seeds)} channel seeds)")
        print("=" * 104)
        print(p4["ablation_df"].round(3).to_string(index=False))
        print("\n" + "=" * 104)
        print(" PHASE 4 COMPLEXITY / SIGNALLING OVERHEAD")
        print("=" * 104)
        print(p4["complexity_df"].round(3).to_string(index=False))
        for fp in p4["figure_paths"]:
            print(f"  * Plot -> {fp.name}")
        print("\n  (DP / Lagrangian gap analysis: python -m uav_opt.experiments.sensitivity gap)")
        print(f"\n  * Total Runtime      : {time.perf_counter() - t_pipeline_start:.2f} seconds")
        print(f"  * Output Directory   : {run_dir.resolve()}")
        return 0

    if cfg.scenario == "paper":
        print(f"\n[Phase 1] Running Faithful Base-Paper Reproduction ({cfg.dqn_episodes}x{cfg.dqn_episode_steps} DQN, {len(cfg.eval_seeds)} seeds)...")
        repro = run_paper_reproduction(cfg, output_dir=run_dir, seed=cfg.master_seed)
        print("\n" + "=" * 104)
        print(f" BASE PAPER SUMMARY (Mean +/- 95% CI across {len(cfg.eval_seeds)} seeds)")
        print("=" * 104)
        print(repro["summary_df"].round(3).to_string(index=False))
        print("\n" + "=" * 104)
        print(" TABLE III: PER-DISTANCE QUALITY & BANDWIDTH (MHz)")
        print("=" * 104)
        print(repro["table3_df"].round(3).to_string(index=False))
        acc = repro["acceptance"]
        print("\nACCEPTANCE CHECKS:")
        print(f"  * Ordering DQN > PF > RR > Best-CQI : {acc['order_dqn_gt_pf_gt_rr_gt_bestcqi']}")
        print(f"  * Best-CQI highest sum-rate         : {acc['bestcqi_highest_sum_rate']}")
        print(f"  * Best-CQI lowest quality           : {acc['bestcqi_lowest_quality']}")
        print(f"  * DQN gain over PF                  : {acc['dqn_gain_over_pf_pct']:+.2f}%  (paper: up to +{acc['paper_reported_gain_pct']:.2f}%)")
        print(f"  * Within 3 pp of the paper's gain   : {acc['dqn_gain_within_3pp_of_paper']}")
        plot_paths = generate_paper_figures(run_dir, repro, show_plots=not args.no_show)
        for p in plot_paths:
            print(f"  * Plot -> {p.name}")
        print(f"\n  * Total Runtime      : {time.perf_counter() - t_pipeline_start:.2f} seconds")
        return 0

    print("\n[Step 1/6] Training C2 Lightweight LSTM CQI Predictor...")
    t0 = time.perf_counter()
    predictor, pred_stats = train_cqi_predictor(cfg, seed=cfg.master_seed)
    print(
        f"           -> Done in {time.perf_counter() - t0:.2f}s | "
        f"LSTM MAE={pred_stats['lstm_mae']:.3f} (+/-1 CQI Acc={pred_stats['lstm_acc_1cqi']:.1f}%) "
        f"vs Persistence MAE={pred_stats['persistence_mae']:.3f} ({pred_stats['persistence_acc_1cqi']:.1f}%)"
    )

    print(f"\n[Step 2/6] Training Base Paper PyTorch DQN ({cfg.dqn_episodes} episodes)...")
    t0 = time.perf_counter()
    dqn_agent, dqn_hist = train_base_dqn(cfg, seed=cfg.master_seed)
    print(
        f"           -> Done in {time.perf_counter() - t0:.2f}s | "
        f"Final 10-Ep Avg Gain={dqn_hist['dqn_reward_ma'].iloc[-1]:.2f} | "
        f"Mean Alpha={dqn_hist['dqn_mean_alpha'].iloc[-5:].mean():.2f}"
    )

    dqn_c3_agent = None
    if args.dqn_repair_train:
        print("           Training a second DQN with the C3 repair step inside the loop...")
        t0 = time.perf_counter()
        dqn_c3_agent, dqn_c3_hist = train_base_dqn(cfg, seed=cfg.master_seed, inner="c3")
        dqn_c3_hist.to_csv(run_dir / "dqn_c3_training.csv", index=False)
        print(
            f"           -> Done in {time.perf_counter() - t0:.2f}s | "
            f"Final 10-Ep Avg Reward={dqn_c3_hist['dqn_reward_ma'].iloc[-1]:.2f} | "
            f"Mean Alpha={dqn_c3_hist['dqn_mean_alpha'].iloc[-5:].mean():.2f}"
        )

    print(f"\n[Step 3/6] Training Proposed Per-UAV Learner [{cfg.rl_algo.upper()}] ({cfg.ppo_episodes} episodes)...")
    t0 = time.perf_counter()
    if cfg.rl_algo == "ppo":
        ppo_agent, ppo_hist = train_attention_ppo(cfg, predictor=predictor, seed=cfg.master_seed)
    else:
        ppo_agent, ppo_hist = train_offpolicy_agent(cfg, algo=cfg.rl_algo, predictor=predictor, seed=cfg.master_seed)
    print(
        f"           -> Done in {time.perf_counter() - t0:.2f}s | "
        f"Final 8-Ep Avg Reward={ppo_hist['ppo_reward_ma'].iloc[-1]:.2f} | "
        f"Alpha Close={ppo_hist['ppo_alpha_close'].iloc[-5:].mean():.2f} vs Edge={ppo_hist['ppo_alpha_edge'].iloc[-5:].mean():.2f} | "
        f"Outage={ppo_hist['ppo_outage'].iloc[-5:].mean() * 100:.1f}% (target {cfg.outage_target * 100:.0f}%)"
    )

    print(f"\n[Step 4/6] Evaluating All Schedulers across {len(cfg.eval_seeds)} Independent Seeds...")
    t0 = time.perf_counter()
    rep_results, rep_ep, summary_df, dist_df = run_multi_seed_benchmark(
        cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor, dqn_c3_agent=dqn_c3_agent
    )
    print(f"           -> Done in {time.perf_counter() - t0:.2f}s")

    print("\n[Step 5/6] Running Scalability, Robustness & Ablation Studies...")
    t0 = time.perf_counter()
    per_seed = summary_df.attrs.get("per_seed")
    if per_seed is not None:
        from uav_opt.experiments.benchmark import paired_significance

        per_seed.to_csv(run_dir / "benchmark_per_seed.csv", index=False)
        algs = set(per_seed["algorithm"])
        wanted = [
            ("PF + C3 Repair", "PF + Filter (No Repair)"),
            ("RR + C3 Repair", "RR + Filter (No Repair)"),
            ("PF + Filter (No Repair)", "Proportional Fair (PF)"),
            ("RR + Filter (No Repair)", "Round Robin (RR)"),
            ("Ablation: DQN + C3 Repair", "RR + C3 Repair"),
            ("Ablation: DQN + C3 Repair", "PF + C3 Repair"),
            ("DQN (C3-trained) + C3 Repair", "RR + C3 Repair"),
            ("DQN (C3-trained) + C3 Repair", "Ablation: DQN + C3 Repair"),
            ("RR + C3 Repair", "Round Robin (RR)"),
            ("PF + C3 Repair", "Proportional Fair (PF)"),
            ("Ablation: DQN + C3 Repair", "Base Paper (DQN)"),
            ("Proposed (C1-C5)", "RR + C3 Repair"),
            ("Proposed (C1-C5)", "Ablation: DQN + C3 Repair"),
        ]
        sig = paired_significance(per_seed, [p for p in wanted if p[0] in algs and p[1] in algs])
        sig.to_csv(run_dir / "significance_paired.csv", index=False)
        print("\nPaired significance (same seeds, quality A - B):")
        print(sig[["A", "B", "mean_diff_A_minus_B", "ci95_low", "ci95_high", "p_value"]].round(3).to_string(index=False))

    exp_dfs = run_scalability_and_ablation(
        cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor
    )
    print(f"           -> Done in {time.perf_counter() - t0:.2f}s")

    print("\n" + "=" * 104)
    print(f" MULTI-SEED BENCHMARK COMPARISON (Mean across {len(cfg.eval_seeds)} seeds)")
    print("=" * 104)
    print(summary_df.round(3).to_string(index=False))

    print("\n[Step 6/6] Exporting CSVs & Rendering Matplotlib Figures...")
    csv_paths = export_results_csvs(
        output_dir=run_dir,
        summary_df=summary_df,
        dist_df=dist_df,
        ablation_df=exp_dfs["ablation"],
        dqn_hist=dqn_hist,
        ppo_hist=ppo_hist,
        rep_results=rep_results,
        rep_ep=rep_ep,
    )
    for key, p in csv_paths.items():
        print(f"           * CSV [{key:18s}] -> {p.name}")

    plot_paths = generate_all_figures(
        output_dir=run_dir,
        cfg=cfg,
        rep_ep=rep_ep,
        rep_results=rep_results,
        summary_df=summary_df,
        dist_df=dist_df,
        dqn_hist=dqn_hist,
        ppo_hist=ppo_hist,
        pred_stats=pred_stats,
        exp_dfs=exp_dfs,
        show_plots=not args.no_show,
    )
    for p in plot_paths:
        print(f"           * Plot -> {p.name}")

    print(f"\n  * Total Runtime      : {time.perf_counter() - t_pipeline_start:.2f} seconds")
    print(f"  * Output Directory   : {run_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
