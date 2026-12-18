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
    args = parser.parse_args()

    if args.no_tb:
        tb_dir = None
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_prefix = (
            "apt_gnn" if (args.xml and "apartment" in args.xml.lower()) else "stairs_gnn"
        )
        tb_dir = args.tb_dir or f"runs/morpho_v2/{default_prefix}_{stamp}"

    env_cfg = EnvConfig(
        xml_path=args.xml if args.xml else EnvConfig.xml_path,
        enable_terrain=True,
        enable_curriculum=args.xml is None,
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
