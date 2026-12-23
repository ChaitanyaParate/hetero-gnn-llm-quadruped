"""Train Stage 1 of the Goal-Free, FiLM Intent-Conditioned Neural High-Level Controller.

Run manually with:
    python -m morpho_v2.scripts.train_hlc_stage1
"""

from __future__ import annotations

import argparse
from datetime import datetime

from morpho_v2.rl.hlc_env import HlcEnvConfig, HlcSurrogateEnv, build_hlc_map_bank
from morpho_v2.rl.hlc_networks import HlcActorCritic
from morpho_v2.rl.hlc_ppo import HlcPPOConfig, train_hlc_stage1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Goal-Free Neural HLC (2.5D JAX surrogate)")
    parser.add_argument("--total-steps", type=int, default=30_000_000)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--num-maps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5.0e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=str, default="morpho_v2/checkpoints/hlc_stage1")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--reset-std", type=float, default=None, help="Optional reset value for action_log_std")
    parser.add_argument("--tb-dir", type=str, default=None)
    parser.add_argument("--no-tb", action="store_true")
    args = parser.parse_args()

    tb_dir = None if args.no_tb else (args.tb_dir or f"runs/morpho_v2/hlc_stage1_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    print(f"[HLC Stage 1] Building {args.num_maps}-map bank (demo_apartment.xml + procedural indoor arenas)...")
    map_bank = build_hlc_map_bank(num_maps=args.num_maps, seed=args.seed)
    env = HlcSurrogateEnv(map_bank, HlcEnvConfig())
    model = HlcActorCritic()
    ppo_cfg = HlcPPOConfig(
        num_envs=args.num_envs,
        total_steps=args.total_steps,
        lr_init=args.lr,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        tb_log_dir=tb_dir,
        resume_from=args.resume,
        reset_log_std=args.reset_std,
    )
    train_hlc_stage1(env, model, ppo_cfg)


if __name__ == "__main__":
    main()
