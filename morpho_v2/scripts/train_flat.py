"""Day 3: Train Asymmetric PPO (MLP baseline or Metric HeteroGNN) on flat-ground ANYmal-C.

Run manually with:
    python -m morpho_v2.scripts.train_flat --arch gnn
Or MLP baseline:
    python -m morpho_v2.scripts.train_flat --arch mlp
"""

from __future__ import annotations

import argparse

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
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    args = parser.parse_args()

    ckpt_dir = args.checkpoint_dir or f"morpho_v2/checkpoints/flat_{args.arch}"

    env = AnymalEnv(EnvConfig())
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
    )
    train_ppo(env, model, ppo_cfg)


if __name__ == "__main__":
    main()
