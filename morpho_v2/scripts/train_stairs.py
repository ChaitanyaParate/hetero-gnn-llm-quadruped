"""Day 6: Spawn-level stair curriculum training with Metric HeteroGNN + noisy 9x7 heightscan.

Run manually with:
    python -m morpho_v2.scripts.train_stairs --total-steps 25000000
Resume from existing stair checkpoint with stair-climbing rewards & woken exploration:
    python -m morpho_v2.scripts.train_stairs --resume morpho_v2/checkpoints/stairs_gnn/latest.pkl --checkpoint-dir morpho_v2/checkpoints/stairs_gnn_v2 --initial-level 2 --reset-std -0.85 --total-steps 25000000 --lr 4e-4
"""

from __future__ import annotations

import argparse
from datetime import datetime

from morpho_v2.rl import (
    AnymalEnv,
    AsymmetricHeteroGNNActorCritic,
    EnvConfig,
    PPOConfig,
    build_graph_from_mj_model,
    train_ppo,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ANYmal-C stair climbing with spawn curriculum")
    parser.add_argument("--total-steps", type=int, default=25_000_000)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=4.0e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--initial-level", type=int, default=1, help="Starting terrain tile level (0..6)")
    parser.add_argument(
        "--warm-start",
        type=str,
        default="morpho_v2/checkpoints/flat_gnn_dr_smooth/best.pkl",
        help="Phase 1 flat checkpoint for zero-loss warm-start",
    )
    parser.add_argument("--resume", type=str, default=None, help="Existing stair checkpoint to resume")
    parser.add_argument(
        "--reset-std",
        type=float,
        default=None,
        help="Optional log_std reset on resume/warm-start (e.g. -0.85 -> std=0.43)",
    )
    parser.add_argument("--checkpoint-dir", type=str, default="morpho_v2/checkpoints/stairs_gnn")
    parser.add_argument(
        "--xml",
        type=str,
        default=None,
        help="Optional custom terrain XML e.g. morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml",
    )
    parser.add_argument("--tb-dir", type=str, default=None)
    parser.add_argument("--no-tb", action="store_true", help="Disable TensorBoard logging")
    parser.add_argument(
        "--no-crash-term",
        action="store_true",
        help="Disable wall/obstacle crash termination",
    )
    parser.add_argument(
        "--stair-mastery",
        action="store_true",
        help="Obstacle-free 8-step Stair-Mastery mode (10-16 cm, fearless fast straight climbing)",
    )
    parser.add_argument(
        "--trip-recovery",
        action="store_true",
        help="Enable stair leg-snag trips, mid-stumble spawns, relaxed survival window & fall penalty for self-saving reflexes",
    )
    args = parser.parse_args()

    xml_path = args.xml
    if args.stair_mastery and xml_path is None:
        xml_path = "morpho_v2/assets/anybotics_anymal_c/scene_stair_mastery.xml"

    if args.no_tb:
        tb_dir = None
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.stair_mastery and args.trip_recovery:
            default_prefix = "stair_recovery_gnn"
        elif args.stair_mastery:
            default_prefix = "stair_mastery_gnn"
        elif xml_path and "apartment" in xml_path.lower():
            default_prefix = "apt_gnn"
        else:
            default_prefix = "stairs_gnn"
        tb_dir = args.tb_dir or f"runs/morpho_v2/{default_prefix}_{stamp}"

    if args.stair_mastery:
        env_cfg = EnvConfig(
            xml_path=xml_path,
            enable_terrain=True,
            enable_curriculum=False,
            initial_terrain_level=args.initial_level,
            enable_dr=True,
            enable_pushes=True,
            obs_noise_scale=1.0,
            lidar_noise_scale=1.0,
            episode_length=600,
            cmd_resample_steps=300,
            stand_prob=0.10,
            target_swing_foot_z=0.25,
            min_base_height=0.16 if args.trip_recovery else 0.24,
            max_tilt_gz=-0.25 if args.trip_recovery else -0.5,
            long_stair_spawn_prob=0.45,
            stair_spawn_prob=0.45,
            terminate_on_crash=False,
            enable_trip_spawns=args.trip_recovery,
            trip_spawn_prob=0.25,
            trip_spawn_max_tilt_rad=0.56,
            trip_spawn_max_ang_vel=1.5,
            enable_leg_trips=args.trip_recovery,
            trip_interval_range=(100, 220),
            trip_hold_steps_range=(4, 10),
            w_alive=1.0 if args.trip_recovery else 0.0,
            w_fall_penalty=-3.0 if args.trip_recovery else 0.0,
            w_trot_gait=0.0,
            w_duty_sym=0.0,
            w_lift_sym=0.0,
            use_rospug_cmd_sampling=True,
            use_decoupled_vel_rewards=True,
            w_track_vx=4.0,
            w_track_vy=1.5,
            w_vy_drift_l1=-1.5,
            w_yaw_drift_l1=-1.5,
            straight_ang_vel_sigma_sq=0.02,
            turn_ang_vel_sigma_sq=0.08,
            lin_vel_axis_sigma_sq=0.12,
            w_track_lin_vel=4.5,
            w_track_ang_vel=3.0,
            enable_heading_cmd=True,
            heading_kp=1.8,
            w_heading_err=-2.5,
            w_dir_align=2.5,
            w_ortho_drift=-2.5,
            w_pos_stuck=-4.0,
            w_stumble=-2.0,
            stuck_dist_thresh=0.35,
            w_feet_air_time_per_leg=(1.5, 1.5, 1.5, 1.5),
            w_foot_clearance_per_leg=(1.8, 1.8, 1.8, 1.8),
            w_lin_vel_z=-0.1,
            w_orientation=-2.0 if args.trip_recovery else -1.5,
            pitch_orient_scale=0.25 if args.trip_recovery else 0.15,
            w_base_height=-6.0,
            w_action_rate=-0.03 if args.trip_recovery else -0.05,
            w_action_smooth2=-0.015 if args.trip_recovery else -0.02,
            w_dof_acc=-2.0e-7 if args.trip_recovery else -4.0e-7,
            w_dof_vel=-5.0e-4,
        )
    else:
        env_cfg = EnvConfig(
            xml_path=xml_path if xml_path else EnvConfig.xml_path,
            enable_terrain=True,
            enable_curriculum=xml_path is None,
            initial_terrain_level=args.initial_level,
            enable_dr=True,
            enable_pushes=True,
            obs_noise_scale=1.0,
            lidar_noise_scale=1.0,
            episode_length=600,  # 12 s episodes for faster curriculum graduation
            cmd_resample_steps=300,
            stand_prob=0.10,
            target_swing_foot_z=0.23,
            min_base_height=0.24,
            long_stair_spawn_prob=0.35,
            stair_spawn_prob=0.35,
            terminate_on_crash=not args.no_crash_term,
            # Remove diagonal symmetry constraints so legs climb stairs asynchronously
            w_trot_gait=0.0,
            w_duty_sym=0.0,
            w_lift_sym=0.0,
            # Stronger forward velocity & directional drive vs gentle stumble shaping
            w_track_lin_vel=3.5,
            w_dir_align=2.0,
            w_ortho_drift=-2.5,
            w_pos_stuck=-3.0,
            w_stumble=-0.8,
            stuck_dist_thresh=0.35,
            # Higher stair clearance + brisker knee motion + slope-friendly pitch
            w_feet_air_time_per_leg=(1.5, 1.5, 1.5, 1.5),
            w_foot_clearance_per_leg=(1.8, 1.8, 1.8, 1.8),
            w_lin_vel_z=-0.3,
            w_orientation=-1.5,
            pitch_orient_scale=0.30,
            w_base_height=-8.0,
            w_action_rate=-0.05,
            w_action_smooth2=-0.02,
            w_dof_acc=-4.0e-7,
            w_dof_vel=-5.0e-4,
        )
    env = AnymalEnv(env_cfg)
    if env._spawn_bank is not None:
        n_st = env._stair_spawn_bank.shape[0] if env._stair_spawn_bank is not None else 0
        n_ls = env._long_stair_spawn_bank.shape[0] if env._long_stair_spawn_bank is not None else 0
        print(
            f"[Env] Custom terrain '{env_cfg.xml_path}': {env._spawn_bank.shape[0]} cells "
            f"({n_ls} 8-step stair cells @ {env_cfg.long_stair_spawn_prob:.0%}, "
            f"{n_st} stair-zone cells @ {env_cfg.stair_spawn_prob:.0%})."
        )
    graph = build_graph_from_mj_model(env.mj_model, env._qpos0_np)
    model = AsymmetricHeteroGNNActorCritic(
        graph=graph,
        history_len=env.cfg.history_len,
        d_model=64,
        num_heads=4,
        num_layers=2,
        terrain_dim=env.terrain_dim,
    )

    ppo_cfg = PPOConfig(
        num_envs=args.num_envs,
        total_steps=args.total_steps,
        lr_init=args.lr,
        lr_end=1.0e-4,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        tb_log_dir=tb_dir,
        resume_from=args.resume,
        warm_start_from=None if args.resume else args.warm_start,
        reset_log_std=args.reset_std,
    )
    train_ppo(env, model, ppo_cfg)


if __name__ == "__main__":
    main()
