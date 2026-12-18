"""Manual verification tests and viewer for Phase 2 — Day 5 Box-Stair Arena.

Run manually with:
    python -m morpho_v2.scripts.test_day5_arena
Optional visual inspection in MuJoCo viewer (default level 4 = 16 cm stairs):
    python -m morpho_v2.scripts.test_day5_arena --viewer --level 4
"""

from __future__ import annotations

import argparse
import os
import time

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from morpho_v2.rl import (
    DEFAULT_STAIRS_XML,
    AnymalEnv,
    AsymmetricHeteroGNNActorCritic,
    EnvConfig,
    StaticGraphSpec,
    build_default_arena,
    build_graph_from_mj_model,
    generate_arena_xml,
    load_checkpoint,
    make_synthetic_hexapod_graph,
    transfer_flat_params_to_terrain,
    yaw_to_quat,
)
from morpho_v2.rl.terrain_arena import compute_heightscan, query_terrain_height, sample_spawn_pose


def check_xml_and_mjray_parity() -> None:
    print("=== 1. Box-Stair XML & mj_ray Parity Check ===")
    xml_path = generate_arena_xml(DEFAULT_STAIRS_XML)
    arena = build_default_arena()
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    # Confirm all 56 terrain boxes exist and live in group 0 (visible to mj_multiRay)
    for box in arena.boxes:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, box.name)
        assert gid >= 0, f"Missing terrain box {box.name} in XML!"
        assert int(m.geom_group[gid]) == 0, f"Box {box.name} has group {m.geom_group[gid]}, expected 0"

    floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert floor_id >= 0 and int(m.geom_group[floor_id]) == 0

    # Sample 100 XY test points across the full walled 3x3 (-9..+9 m) stair arena + walls
    rng = np.random.default_rng(0)
    pts = [[rng.uniform(-8.9, 8.9), rng.uniform(-8.9, 8.9)] for _ in range(90)]
    pts.extend(
        [
            [0.0, 0.0],
            [0.0, -6.0],
            [0.0, -3.20],
            [0.0, 6.0],
            [1.25, 6.0],
            [2.00, 6.0],
            [2.85, 6.0],
            [6.0, 0.0],
            [9.20, 0.0],
            [0.0, 9.20],
        ]
    )
    pts_np = np.asarray(pts[:100], dtype=np.float64)

    box_c, box_h, box_z, scan_off, _ = arena.to_jax_arrays()
    jax_z = np.asarray(query_terrain_height(jnp.asarray(pts_np, dtype=jnp.float32), box_c, box_h, box_z))

    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid_out = np.zeros(1, dtype=np.int32)
    ray_z = np.zeros(len(pts_np), dtype=np.float64)
    for i, (px, py) in enumerate(pts_np):
        pnt = np.array([px, py, 5.0], dtype=np.float64)
        dist = mujoco.mj_ray(m, d, pnt, vec, geomgroup, 1, -1, geomid_out)
        assert dist >= 0.0, f"mj_ray missed terrain at ({px:.2f}, {py:.2f})!"
        ray_z[i] = 5.0 - dist

    max_err = float(np.max(np.abs(jax_z - ray_z)))
    assert max_err < 1e-4, f"Analytic terrain vs mj_ray mismatch: {max_err}"

    # Verify heightscan convention: 0.0 on Level 0 flat top (z_g=0.09 -> base=0.62), -0.16 ahead of crater step
    flat_scan = np.asarray(
        compute_heightscan(
            jnp.array([0.0, 0.0, 0.09 + 0.53]),
            jnp.array([1.0, 0.0, 0.0, 0.0]),
            scan_off,
            box_c,
            box_h,
            box_z,
        )
    )
    assert np.allclose(flat_scan, 0.0, atol=1e-5), f"Expected flat scan 0.0, got {flat_scan[:5]}"

    riser_scan = np.asarray(
        compute_heightscan(
            jnp.array([0.45, 6.0, 0.53]),  # inside 16cm crater facing +X (+0.75m reaches x=1.20m)
            jnp.array([1.0, 0.0, 0.0, 0.0]),
            scan_off,
            box_c,
            box_h,
            box_z,
        )
    )
    assert np.isclose(riser_scan.min(), -0.16, atol=1e-5), f"Expected -0.16 riser, got {riser_scan.min()}"

    # Verify perimeter wall height == 1.60 m and Level 5 crater profile [0.00, 0.16, 0.48, 0.16]
    wall_z = float(
        query_terrain_height(jnp.array([9.20, 0.0], dtype=jnp.float32), box_c, box_h, box_z)
    )
    assert np.isclose(wall_z, 1.60, atol=1e-5), f"Expected wall height 1.60 m, got {wall_z}"

    # Verify Level 5 (16 cm inverted crater): center=0.00, r0=0.16, crest=0.48, outer_r4=0.16 m
    crater_z = np.asarray(
        query_terrain_height(
            jnp.array([[0.0, 6.0], [1.25, 6.0], [2.00, 6.0], [2.85, 6.0]], dtype=jnp.float32),
            box_c,
            box_h,
            box_z,
        )
    )
    assert np.allclose(crater_z, [0.0, 0.16, 0.48, 0.16], atol=1e-5), f"Unexpected crater heights: {crater_z}"
    print(f"{len(arena.boxes)} static boxes in group=0 verified | mj_ray max_err={max_err:.2e} m")
    print(f"9x7 heightscan verified (flat={flat_scan.mean():.4f} m, 16cm riser min={riser_scan.min():.4f} m)")
    print(f"16cm inverted crater profile={np.round(crater_z, 2).tolist()} m OK")
    print("PASS: XML & mj_ray exact parity verified.\n")


def check_terrain_env_and_sps(batch_size: int = 2048, steps: int = 100) -> AnymalEnv:
    print(f"=== 2. Terrain Env Contract & GPU Benchmark ({batch_size} envs x {steps} steps) ===")
    cfg = EnvConfig(
        enable_terrain=True,
        enable_dr=True,
        enable_pushes=True,
        obs_noise_scale=1.0,
    )
    env = AnymalEnv(cfg)
    assert env.actor_obs_dim == 192, f"Expected 192, got {env.actor_obs_dim}"
    assert env.critic_obs_dim == 263, f"Expected 263, got {env.critic_obs_dim}"

    v_reset = jax.jit(jax.vmap(env.reset))
    v_step = jax.jit(jax.vmap(env.step))
    states = v_reset(jax.random.split(jax.random.PRNGKey(12), batch_size))
    assert states.actor_obs.shape == (batch_size, 192)
    assert states.critic_obs.shape == (batch_size, 263)

    def rollout(st, key):
        def body(carry, _):
            s, k = carry
            k, sub = jax.random.split(k)
            acts = jax.random.uniform(sub, (batch_size, 12), minval=-0.3, maxval=0.3)
            ns = v_step(s, acts)
            return (ns, k), ns.reward

        (fs, _), rews = jax.lax.scan(body, (st, key), None, length=steps)
        return fs, rews

    jit_rollout = jax.jit(rollout)
    t0 = time.time()
    s1, r1 = jit_rollout(states, jax.random.PRNGKey(1))
    s1.actor_obs.block_until_ready()
    t1 = time.time()

    s2, r2 = jit_rollout(s1, jax.random.PRNGKey(2))
    s2.actor_obs.block_until_ready()
    t2 = time.time()

    assert not bool(jnp.any(jnp.isnan(s2.actor_obs))), "NaN in terrain actor_obs!"
    assert not bool(jnp.any(jnp.isnan(s2.critic_obs))), "NaN in terrain critic_obs!"
    assert not bool(jnp.any(jnp.isnan(r2))), "NaN in terrain rewards!"

    policy_sps = (batch_size * steps) / (t2 - t1)
    physics_sps = policy_sps * env.cfg.decimation
    print(f"actor_obs_dim={env.actor_obs_dim}, critic_obs_dim={env.critic_obs_dim}")
    print(f"JIT compile + 1st rollout: {t1 - t0:.2f}s")
    print(f"2nd rollout ({batch_size} x {steps} steps): {t2 - t1:.2f}s")
    print(f"Throughput: {policy_sps:,.0f} policy steps/s | {physics_sps:,.0f} physics steps/s")
    print("PASS: Terrain Env + DR + noisy 9x7 heightscan verified with zero NaNs.\n")
    return env


def check_weight_transfer_and_hexapod(env: AnymalEnv) -> None:
    print("=== 3. Phase 1 -> Phase 2 Zero-Loss Weight Transfer & Hexapod Check ===")
    graph = build_graph_from_mj_model(env.mj_model, env._qpos0_np)
    flat_model = AsymmetricHeteroGNNActorCritic(graph=graph, history_len=3, terrain_dim=0)
    terr_model = AsymmetricHeteroGNNActorCritic(graph=graph, history_len=3, terrain_dim=63)

    init_terr = terr_model.init(
        jax.random.PRNGKey(99), jnp.zeros((1, 192)), jnp.zeros((1, 263))
    )

    smooth_ckpt = "morpho_v2/checkpoints/flat_gnn_dr_smooth/best.pkl"
    if os.path.exists(smooth_ckpt):
        ckpt = load_checkpoint(smooth_ckpt)
        flat_params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
        src_desc = smooth_ckpt
    else:
        flat_params = flat_model.init(
            jax.random.PRNGKey(0), jnp.zeros((1, 129)), jnp.zeros((1, 137))
        )
        src_desc = "random Phase-1 init"

    transferred = transfer_flat_params_to_terrain(flat_params, init_terr)

    rng = jax.random.PRNGKey(5)
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    proprio_cmd = jax.random.normal(k1, (8, 129))
    priv = jax.random.normal(k2, (8, 8))
    noisy_scan = jax.random.normal(k3, (8, 63))
    clean_scan = jax.random.normal(k4, (8, 63))

    flat_a = proprio_cmd
    flat_c = jnp.concatenate([proprio_cmd, priv], axis=-1)
    terr_a = jnp.concatenate([proprio_cmd, noisy_scan], axis=-1)
    terr_c = jnp.concatenate([terr_a, priv, clean_scan], axis=-1)

    m_flat, std_flat, v_flat = flat_model.apply(flat_params, flat_a, flat_c)
    m_terr, std_terr, v_terr = terr_model.apply(transferred, terr_a, terr_c)

    actor_diff = float(jnp.max(jnp.abs(m_flat - m_terr)))
    std_diff = float(jnp.max(jnp.abs(std_flat - std_terr)))
    critic_diff = float(jnp.max(jnp.abs(v_flat - v_terr)))
    assert actor_diff < 1e-5, f"Actor transfer mismatch: {actor_diff}"
    assert std_diff < 1e-6, f"Std transfer mismatch: {std_diff}"
    assert critic_diff < 1e-5, f"Critic transfer mismatch: {critic_diff}"
    print(f"Transferred from {src_desc}")
    print(f"Max parity diff: actor={actor_diff:.2e}, std={std_diff:.2e}, critic={critic_diff:.2e}")

    hex_graph = make_synthetic_hexapod_graph()
    hex_obs = jnp.zeros((2, 3 * (6 + 3 * hex_graph.num_joints) + 3 + 63), dtype=jnp.float32)
    hex_mean, _ = terr_model.apply(
        transferred,
        hex_obs,
        *hex_graph.to_jax_arrays(),
        method=terr_model.act_for_graph,
    )
    assert hex_mean.shape == (2, 18) and not bool(jnp.any(jnp.isnan(hex_mean)))
    print(f"18-DOF synthetic hexapod + 63-D scan output shape={hex_mean.shape} OK!")
    print("PASS: Zero-loss transfer & morphology-agnostic terrain inference verified.\n")


def run_terrain_viewer(level: int, policy_path: str | None) -> None:
    print(f"=== 4. MuJoCo Arena Viewer (spawn level={level}) ===")
    xml_path = generate_arena_xml(DEFAULT_STAIRS_XML)
    arena = build_default_arena()
    box_c, box_h, box_z, scan_off, tile_centers = arena.to_jax_arrays()

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q_nom = d.qpos[7:].copy().astype(np.float32)

    sx, sy, syaw = sample_spawn_pose(
        jax.random.PRNGKey(level + 10), jnp.int32(level), tile_centers
    )
    z_g = float(
        query_terrain_height(jnp.array([sx, sy], dtype=jnp.float32), box_c, box_h, box_z)
    )
    d.qpos[0] = float(sx)
    d.qpos[1] = float(sy)
    d.qpos[2] = z_g + 0.56
    d.qpos[3:7] = np.asarray(yaw_to_quat(syaw), dtype=np.float64)
    d.ctrl[:] = q_nom
    mujoco.mj_forward(m, d)

    act_fn = None
    action_scale = 0.5
    action_clip = 2.5
    action_alpha = 1.0
    history_len = 3
    terrain_dim = 0
    rms_mean = None
    rms_std = None

    if policy_path:
        ckpt = load_checkpoint(policy_path)
        ecfg = ckpt["env_cfg"]
        mcfg = ckpt["model_cfg"]
        action_scale = float(ecfg.get("action_scale", 0.5))
        action_clip = float(ecfg.get("action_clip", 2.5))
        action_alpha = float(ecfg.get("action_filter_alpha", 0.6))
        history_len = int(ecfg.get("history_len", 3))
        terrain_dim = int(mcfg.get("terrain_dim", 0))
        graph = StaticGraphSpec.from_dict(mcfg["graph"])
        net = AsymmetricHeteroGNNActorCritic(
            graph=graph,
            history_len=int(mcfg["history_len"]),
            d_model=int(mcfg["d_model"]),
            num_heads=int(mcfg["num_heads"]),
            num_layers=int(mcfg["num_layers"]),
            terrain_dim=terrain_dim,
            critic_hidden=tuple(mcfg["critic_hidden"]),
        )
        params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
        rms_mean = np.asarray(ckpt["actor_rms"]["mean"], dtype=np.float32)
        rms_std = np.sqrt(np.maximum(np.asarray(ckpt["actor_rms"]["var"], dtype=np.float32), 1e-4))

        @jax.jit
        def _act(obs_arr: jax.Array) -> jax.Array:
            mean, _ = net.apply(params, obs_arr, method=net.act)
            return jnp.clip(mean, -action_clip, action_clip)

        act_fn = _act

    def _quat_rot_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        w = q[0]
        u = -q[1:4]
        t = 2.0 * np.cross(u, v)
        return v + w * t + np.cross(u, t)

    last_action = np.zeros(12, dtype=np.float32)
    q_b = d.qpos[3:7]
    init_frame = np.concatenate(
        [
            _quat_rot_inv(q_b, np.array([0.0, 0.0, -1.0], dtype=np.float32)),
            d.qvel[3:6] * 0.25,
            d.qpos[7:] - q_nom,
            d.qvel[6:] * 0.05,
            last_action,
        ]
    ).astype(np.float32)
    history = np.repeat(init_frame[None, :], history_len, axis=0)
    cmd = np.array([0.6, 0.0, 0.0], dtype=np.float32)

    print(
        f"Spawned at level {level}: ({d.qpos[0]:.2f}, {d.qpos[1]:.2f}, {d.qpos[2]:.2f}m). "
        "Close viewer to exit."
    )
    try:
        with mujoco.viewer.launch_passive(m, d) as viewer:
            while viewer.is_running():
                t0 = time.time()
                if act_fn is not None:
                    q_b = d.qpos[3:7]
                    frame = np.clip(
                        np.concatenate(
                            [
                                _quat_rot_inv(q_b, np.array([0.0, 0.0, -1.0], dtype=np.float32)),
                                d.qvel[3:6] * 0.25,
                                d.qpos[7:] - q_nom,
                                d.qvel[6:] * 0.05,
                                last_action,
                            ]
                        ).astype(np.float32),
                        -20.0,
                        20.0,
                    )
                    history = np.concatenate([frame[None, :], history[:-1]], axis=0)
                    parts = [history.reshape(-1), cmd]
                    if terrain_dim > 0:
                        scan = np.asarray(
                            compute_heightscan(
                                jnp.asarray(d.qpos[0:3], dtype=jnp.float32),
                                jnp.asarray(q_b, dtype=jnp.float32),
                                scan_off,
                                box_c,
                                box_h,
                                box_z,
                            )
                        )
                        parts.append(scan)
                    obs = np.concatenate(parts, axis=0)
                    norm_obs = np.clip((obs - rms_mean) / rms_std, -10.0, 10.0)
                    raw_act = np.asarray(act_fn(jnp.asarray(norm_obs)), dtype=np.float32)
                    act = action_alpha * raw_act + (1.0 - action_alpha) * last_action
                    d.ctrl[:] = q_nom + action_scale * act
                    last_action = act
                for _ in range(10):
                    mujoco.mj_step(m, d)
                viewer.sync()
                rem = 0.02 - (time.time() - t0)
                if rem > 0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Day 5 multi-tile stair arena and heightscan")
    parser.add_argument("--viewer", action="store_true", help="Open MuJoCo viewer on scene_stairs_v2.xml")
    parser.add_argument("--level", type=int, default=6, choices=range(7), help="Terrain spawn level (0..6)")
    parser.add_argument("--policy", type=str, default=None)
    args = parser.parse_args()

    check_xml_and_mjray_parity()
    env = check_terrain_env_and_sps()
    check_weight_transfer_and_hexapod(env)
    if args.viewer:
        run_terrain_viewer(args.level, args.policy)


if __name__ == "__main__":
    main()
