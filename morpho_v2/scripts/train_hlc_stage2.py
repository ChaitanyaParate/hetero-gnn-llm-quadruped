"""Train Stage 2 of the Goal-Free Neural HLC closed-loop in MJX over frozen stair_recovery_gnn.

Run manually with:
    python -m morpho_v2.scripts.train_hlc_stage2 \
        --resume morpho_v2/checkpoints/hlc_stage1_polish/best.pkl
"""

from __future__ import annotations

import argparse
from datetime import datetime

from morpho_v2.rl.hlc_mjx_env import HlcMjxEnv, HlcMjxEnvConfig
from morpho_v2.rl.hlc_networks import HlcActorCritic
from morpho_v2.rl.hlc_ppo import HlcPPOConfig, train_hlc_ppo


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Goal-Free Neural HLC closed-loop in MJX over frozen HeteroGNN LLC"
    )
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint to resume from (default: train from scratch)")
    parser.add_argument("--llc-checkpoint", type=str, default="morpho_v2/checkpoints/stair_recovery_gnn/best.pkl")
    parser.add_argument("--xml", type=str, default="morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml")
    parser.add_argument("--checkpoint-dir", type=str, default="morpho_v2/checkpoints/hlc_stage2")
    parser.add_argument("--total-steps", type=int, default=800_000, help="HLC steps (x5 = 50 Hz MJX steps)")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--episode-length", type=int, default=600, help="HLC steps per episode @ 10 Hz (600 = 60 s)")
    parser.add_argument("--rollout-steps", type=int, default=16)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--long-stair-spawn-prob", type=float, default=0.15)
    parser.add_argument("--stair-spawn-prob", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lr-end", type=float, default=2.0e-5)
    parser.add_argument("--ent-coef", type=float, default=0.0015)
    parser.add_argument("--reset-std", type=float, default=None, help="Optional reset value for action_log_std")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tb-dir", type=str, default=None)
    parser.add_argument("--no-tb", action="store_true")
    args = parser.parse_args()

    resume_from = args.resume if (args.resume and args.resume.strip()) else None
    tb_dir = (
        None
        if args.no_tb
        else (args.tb_dir or f"runs/morpho_v2/hlc_stage2_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    )

    if resume_from is None:
        print("[HLC Stage 2] Training FROM SCRATCH (no resume)")
    print(
        f"[HLC Stage 2] Initializing closed-loop MJX env ({args.xml}) "
        f"with frozen LLC ({args.llc_checkpoint})..."
    )
    env = HlcMjxEnv(
        HlcMjxEnvConfig(
            demo_xml=args.xml,
            llc_checkpoint=args.llc_checkpoint,
            episode_length=args.episode_length,
            long_stair_spawn_prob=args.long_stair_spawn_prob,
            stair_spawn_prob=args.stair_spawn_prob,
        )
    )
    model = HlcActorCritic()
    ppo_cfg = HlcPPOConfig(
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_steps=args.total_steps,
        num_minibatches=args.num_minibatches,
        lr_init=args.lr,
        lr_end=args.lr_end,
        ent_coef=args.ent_coef,
        seed=args.seed,
        log_interval=5,
        save_interval=20,
        min_best_update=5,
        checkpoint_dir=args.checkpoint_dir,
        tb_log_dir=tb_dir,
        resume_from=resume_from,
        reset_log_std=args.reset_std,
        stage_name="Stage 2 (Closed-Loop MJX)",
        tb_prefix="hlc_stage2",
    )
    train_hlc_ppo(env, model, ppo_cfg)


if __name__ == "__main__":
    main()
