"""Manual verification tests for Day 3b Metric HeteroGNN.

Run manually with:
    python -m morpho_v2.scripts.test_gnn
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from morpho_v2.rl import (
    AnymalEnv,
    AsymmetricHeteroGNNActorCritic,
    EnvConfig,
    build_graph_from_mj_model,
    make_synthetic_hexapod_graph,
)


def main() -> None:
    print("=== 1. ANYmal-C Metric Kinematic Graph Check ===")
    env = AnymalEnv(EnvConfig())
    quad_graph = build_graph_from_mj_model(env.mj_model, env._qpos0_np)
    assert quad_graph.num_nodes == 13
    assert quad_graph.num_joints == 12

    adj_np = np.asarray(quad_graph.adj_mask)
    edge_np = np.asarray(quad_graph.edge_attr)
    j_static_np = np.asarray(quad_graph.joint_static_feats)
    assert np.all(np.isfinite(edge_np))
    assert np.all(np.isfinite(j_static_np))

    print(f"Nodes: {quad_graph.num_nodes} (1 base + {quad_graph.num_joints} joints)")
    print(f"Directed edges (self + hub + tree): {int(adj_np.sum())}")
    print(f"Joint roles (0=HAA,1=HFE,2=KFE): {list(quad_graph.joint_roles)}")
    print("LF leg static feats (pos[3], axis[3], q_nom[1], role[3], mass/10, torque/100):")
    for idx, name in enumerate(("LF_HAA", "LF_HFE", "LF_KFE")):
        print(f"  {name}: {np.round(j_static_np[idx], 3)}")

    print("\n=== 2. HeteroGNN Parameter Count ===")
    model = AsymmetricHeteroGNNActorCritic(
        graph=quad_graph,
        history_len=env.cfg.history_len,
        d_model=64,
        num_heads=4,
        num_layers=3,
    )
    rng = jax.random.PRNGKey(0)
    dummy_a = jnp.zeros((2, env.actor_obs_dim), dtype=jnp.float32)
    dummy_c = jnp.zeros((2, env.critic_obs_dim), dtype=jnp.float32)
    params = model.init(rng, dummy_a, dummy_c)

    total_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    actor_tree = {k: v for k, v in params["params"].items() if k != "critic_net"}
    critic_tree = params["params"]["critic_net"]
    actor_params = sum(x.size for x in jax.tree_util.tree_leaves(actor_tree))
    critic_params = sum(x.size for x in jax.tree_util.tree_leaves(critic_tree))
    print(f"Actor HeteroGNN params : {actor_params:,}")
    print(f"Critic MLP params      : {critic_params:,}")
    print(f"Total params           : {total_params:,}")

    print("\n=== 3. Zero-Shot Variable-Topology Forward Proof (12-DOF -> 18-DOF) ===")
    hex_graph = make_synthetic_hexapod_graph()
    assert hex_graph.num_nodes == 19 and hex_graph.num_joints == 18

    q_static, q_roles, q_adj, q_edge = quad_graph.to_jax_arrays()
    h_static, h_roles, h_adj, h_edge = hex_graph.to_jax_arrays()

    @jax.jit
    def infer_graph(obs, j_static, j_roles, adj, e_attr):
        return model.apply(
            params,
            obs,
            j_static,
            j_roles,
            adj,
            e_attr,
            method=model.act_for_graph,
        )

    quad_obs = jax.random.normal(rng, (4, env.actor_obs_dim), dtype=jnp.float32)
    hex_obs_dim = env.cfg.history_len * (6 + 3 * hex_graph.num_joints) + 3
    hex_obs = jax.random.normal(rng, (4, hex_obs_dim), dtype=jnp.float32)

    q_mean, q_std = infer_graph(quad_obs, q_static, q_roles, q_adj, q_edge)
    h_mean, h_std = infer_graph(hex_obs, h_static, h_roles, h_adj, h_edge)
    assert q_mean.shape == (4, 12) and q_std.shape == (12,)
    assert h_mean.shape == (4, 18) and h_std.shape == (18,)
    assert bool(jnp.all(jnp.isfinite(q_mean))) and bool(jnp.all(jnp.isfinite(h_mean)))
    print(f"Quadruped (N=13) output shape: mean={q_mean.shape}, log_std={q_std.shape}")
    print(f"Hexapod   (N=19) output shape: mean={h_mean.shape}, log_std={h_std.shape} (same weights!)")

    print("\n=== 4. Single-Obs & Batched Forward Latency ===")
    single_obs = jax.random.normal(rng, (env.actor_obs_dim,), dtype=jnp.float32)
    batch_obs = jax.random.normal(rng, (2048, env.actor_obs_dim), dtype=jnp.float32)

    jit_act = jax.jit(lambda x: model.apply(params, x, method=model.act))
    m1, _ = jit_act(single_obs)
    m1.block_until_ready()
    t0 = time.time()
    for _ in range(100):
        m1, _ = jit_act(single_obs)
    m1.block_until_ready()
    t1 = time.time()

    mb, _ = jit_act(batch_obs)
    mb.block_until_ready()
    t2 = time.time()
    for _ in range(50):
        mb, _ = jit_act(batch_obs)
    mb.block_until_ready()
    t3 = time.time()

    print(f"Single-step (1 x 129) : {(t1 - t0) / 100 * 1000:.3f} ms/call")
    print(f"Batched   (2048 x 129): {(t3 - t2) / 50 * 1000:.3f} ms/call")
    print("\nPASS: Metric HeteroGNN verified cleanly.")


if __name__ == "__main__":
    main()
