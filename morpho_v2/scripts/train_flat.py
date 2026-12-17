"""Day 3: Train Asymmetric PPO (MLP baseline or Metric HeteroGNN) on flat-ground ANYmal-C.

Run manually with:
    python -m morpho_v2.scripts.train_flat --arch gnn
Or MLP baseline:
    python -m morpho_v2.scripts.train_flat --arch mlp
"""

from __future__ import annotations

import argparse
from datetime import datetime

from morpho_v2.rl import (
    AnymalEnv,
    AsymmetricHeteroGNNActorCritic,
    AsymmetricMLPActorCritic,
    EnvConfig,
    PPOConfig,
    build_graph_from_mj_model,
    train_ppo,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train flat-ground ANYmal-C Pure-RL policy")
    parser.add_argument("--arch", choices=["mlp", "gnn"], default="mlp")
    parser.add_argument("--total-steps", type=int, default=50_000_000)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=8.0e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to .pkl checkpoint to resume from")
    parser.add_argument("--tb-dir", type=str, default=None)
    parser.add_argument("--no-tb", action="store_true", help="Disable TensorBoard logging")
    parser.add_argument(
        "--dr",
        action="store_true",
        help="Enable Day 4 domain randomization, sensor noise, and velocity pushes",
    )
    args = parser.parse_args()

    suffix = "_dr" if args.dr else ""
    ckpt_dir = args.checkpoint_dir or f"morpho_v2/checkpoints/flat_{args.arch}{suffix}"
    if args.no_tb:
        tb_dir = None
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tb_dir = args.tb_dir or f"runs/morpho_v2/flat_{args.arch}{suffix}_{stamp}"

    env_cfg = (
        EnvConfig(enable_dr=True, enable_pushes=True, obs_noise_scale=1.0)
        if args.dr
        else EnvConfig()
    )
    env = AnymalEnv(env_cfg)
    if args.arch == "gnn":
        graph = build_graph_from_mj_model(env.mj_model, env._qpos0_np)
        model = AsymmetricHeteroGNNActorCritic(
            graph=graph,
            history_len=env.cfg.history_len,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
        )
    else:
        model = AsymmetricMLPActorCritic(action_dim=env.action_dim)

    ppo_cfg = PPOConfig(
        num_envs=args.num_envs,
        total_steps=args.total_steps,
        lr_init=args.lr,
        seed=args.seed,
        checkpoint_dir=ckpt_dir,
        tb_log_dir=tb_dir,
        resume_from=args.resume,
    )
    train_ppo(env, model, ppo_cfg)


if __name__ == "__main__":
    main()
