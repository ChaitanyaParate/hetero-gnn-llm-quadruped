"""Interactive MuJoCo visualizer for the Day 5 box-stair arena, 3D LiDAR, and 9x7 heightscan.

Run manually with:
    python -m morpho_v2.scripts.viz_lidar_arena --level 4
Other handy modes:
    python -m morpho_v2.scripts.viz_lidar_arena --level 4 --spawn top --noisy
    python -m morpho_v2.scripts.viz_lidar_arena --level 1 --policy morpho_v2/checkpoints/flat_gnn_dr_smooth/best.pkl --vx 0.5
"""

from __future__ import annotations

import argparse
import time
from typing import Tuple

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from morpho_v2.rl import (
    DEFAULT_STAIRS_XML,
    AsymmetricHeteroGNNActorCritic,
    StaticGraphSpec,
    build_default_arena,
    generate_arena_xml,
    load_checkpoint,
    yaw_to_quat,
)
from morpho_v2.rl.terrain_arena import (
    NOMINAL_BASE_Z,
    SCAN_NX,
    SCAN_NY,
    add_lidar_noise,
    compute_heightscan,
    query_terrain_height,
)


def _quat_rot_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[0]
    u = -q[1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat_to_yaw_np(q: np.ndarray) -> float:
    w, x, y, z = q[0], q[1], q[2], q[3]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _build_local_lidar_rays(
    rings: int,
    azim: int,
    elev_max_deg: float = 15.0,
    elev_min_deg: float = -65.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute unit ray directions in `lidar_site` frame (+15 deg to -65 deg)."""
    elevs = np.deg2rad(np.linspace(elev_max_deg, elev_min_deg, rings, dtype=np.float64))
    azims = np.deg2rad(np.linspace(0.0, 360.0, azim, endpoint=False, dtype=np.float64))
    rays = []
    beam_sample_mask = []
    r_step = max(1, rings // 4)
    a_step = max(1, azim // 12)
    for ri, el in enumerate(elevs):
        ce, se = np.cos(el), np.sin(el)
        for ai, az in enumerate(azims):
            rays.append([ce * np.cos(az), ce * np.sin(az), se])
            # Sample ~36 forward-hemisphere downward beams to draw as laser lines
            in_front = abs(((az + np.pi) % (2 * np.pi)) - np.pi) <= (0.55 * np.pi)
            beam_sample_mask.append((ri % r_step == 0) and (ai % a_step == 0) and in_front and el < 0.0)
    return np.asarray(rays, dtype=np.float64), np.asarray(beam_sample_mask, dtype=bool)


def _height_to_rgba(z: float) -> np.ndarray:
    """Smooth color ramp for 3D LiDAR hits: 0m blue -> cyan -> green -> yellow -> 0.96m red."""
    t = float(np.clip(z / 0.96, 0.0, 1.0))
    if t < 0.25:
        u = t / 0.25
        return np.array([0.1, 0.3 + 0.7 * u, 1.0, 0.85], dtype=np.float32)
    if t < 0.50:
        u = (t - 0.25) / 0.25
        return np.array([0.1, 1.0, 1.0 - 0.8 * u, 0.85], dtype=np.float32)
    if t < 0.75:
        u = (t - 0.50) / 0.25
        return np.array([0.1 + 0.9 * u, 1.0, 0.2, 0.85], dtype=np.float32)
    u = (t - 0.75) / 0.25
    return np.array([1.0, 1.0 - 0.8 * u, 0.15, 0.90], dtype=np.float32)


def _scan_cell_to_rgba(h_ij: float) -> np.ndarray:
    """Color 9x7 scan cells: green=level, orange/red=step UP, cyan/blue=drop DOWN."""
    if abs(h_ij) < 0.03:
        return np.array([0.15, 0.95, 0.25, 0.95], dtype=np.float32)
    if h_ij <= -0.03:
        u = float(np.clip((-h_ij) / 0.20, 0.0, 1.0))
        return np.array([1.0, 0.65 * (1.0 - u), 0.05, 0.95], dtype=np.float32)
    u = float(np.clip(h_ij / 0.20, 0.0, 1.0))
    return np.array([0.05, 0.80 * (1.0 - 0.65 * u), 1.0, 0.95], dtype=np.float32)


def _choose_spawn(level: int, spawn_mode: str, tile_centers: np.ndarray) -> Tuple[float, float, float]:
    cx, cy = float(tile_centers[level, 0]), float(tile_centers[level, 1])
    if level == 0:
        if spawn_mode == "top":
            return 0.0, -2.35, -np.pi / 2.0  # Facing 16cm pyramid
        return cx, cy, 0.0  # Facing 12cm crater
    if level in (3, 5):  # Inverted stair craters: center pit at z=0, or crest facing inward
        if spawn_mode == "top":
            return cx + 2.05, cy, np.pi
        return cx, cy, 0.0
    if spawn_mode == "top":
        return cx, cy, 0.0
    return cx + 1.15, cy, 0.0  # Near edge of pyramid top descending into connected neighbor


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize ANYmal-C, stair arena, 3D LiDAR, and 9x7 scan")
    parser.add_argument("--level", type=int, default=5, choices=range(7), help="Terrain tile (0..6)")
    parser.add_argument("--spawn", choices=["apron", "top"], default="apron", help="Spawn on stair approach or top landing")
    parser.add_argument("--policy", type=str, default=None, help="Optional trained .pkl checkpoint")
    parser.add_argument("--vx", type=float, default=None)
    parser.add_argument("--vy", type=float, default=None)
    parser.add_argument("--wz", type=float, default=None)
    parser.add_argument("--noisy", action="store_true", help="Visualize noisy/drifted/dropout Actor 9x7 scan")
    parser.add_argument("--rings", type=int, default=12, help="3D LiDAR elevation rings")
    parser.add_argument("--azim", type=int, default=60, help="3D LiDAR azimuth rays per ring")
    parser.add_argument("--no-rays", action="store_true", help="Hide sample cyan LiDAR beam lines")
    parser.add_argument("--no-lidar", action="store_true", help="Hide 3D LiDAR hit point cloud")
    parser.add_argument("--no-grid", action="store_true", help="Hide 9x7 heightscan grid markers")
    args = parser.parse_args()

    xml_path = generate_arena_xml(DEFAULT_STAIRS_XML)
    arena = build_default_arena()
    box_c, box_h, box_z, scan_off, _ = arena.to_jax_arrays()
    scan_off_np = arena.scan_offsets_xy

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q_nom = d.qpos[7:].copy().astype(np.float32)

    lidar_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar_site")
    if lidar_site_id < 0:
        raise RuntimeError("Missing 'lidar_site' on base body in anymal_c_v2.xml!")

    sx, sy, syaw = _choose_spawn(args.level, args.spawn, arena.tile_centers)
    z_ground = float(
        query_terrain_height(jnp.array([sx, sy], dtype=jnp.float32), box_c, box_h, box_z)
    )
    d.qpos[0] = sx
    d.qpos[1] = sy
    d.qpos[2] = z_ground + 0.56
    d.qpos[3:7] = np.asarray(yaw_to_quat(jnp.float32(syaw)), dtype=np.float64)
    d.ctrl[:] = q_nom
    mujoco.mj_forward(m, d)

    # Optional policy setup (works for both Phase 1 129-D flat and Phase 2 192-D terrain ckpts)
    act_fn = None
    action_scale = 0.5
    action_clip = 2.5
    action_alpha = 0.6
    history_len = 3
    terrain_dim = 0
    rms_mean = None
    rms_std = None
    if args.policy:
        ckpt = load_checkpoint(args.policy)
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
            history_len=history_len,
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

    if args.policy and args.vx is None and args.vy is None and args.wz is None:
        cmd = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    else:
        cmd = np.array([args.vx or 0.0, args.vy or 0.0, args.wz or 0.0], dtype=np.float32)

    local_rays, beam_mask = _build_local_lidar_rays(args.rings, args.azim)
    nray = len(local_rays)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geomid_buf = np.zeros(nray, dtype=np.int32)
    dist_buf = np.zeros(nray, dtype=np.float64)
    eye_mat = np.eye(3, dtype=np.float64).reshape(9)
    beam_rgba = np.array([0.0, 0.9, 1.0, 0.35], dtype=np.float32)

    last_action = np.zeros(12, dtype=np.float32)
    q_b = d.qpos[3:7]
    init_frame = np.concatenate(
        [
            _quat_rot_inv_np(q_b, np.array([0.0, 0.0, -1.0], dtype=np.float32)),
            d.qvel[3:6] * 0.25,
            d.qpos[7:] - q_nom,
            d.qvel[6:] * 0.05,
            last_action,
        ]
    ).astype(np.float32)
    history = np.repeat(init_frame[None, :], history_len, axis=0)

    rng = jax.random.PRNGKey(0)
    rng, k_bias, k_jit = jax.random.split(rng, 3)
    ep_z_bias = jax.random.uniform(k_bias, (), minval=-0.03, maxval=0.03)
    ep_xy_jit = jax.random.uniform(k_jit, (2,), minval=-0.03, maxval=0.03)

    print(
        f"Level {args.level} ({args.spawn}) | lidar_site rays={nray} ({args.rings}x{args.azim}) | "
        f"9x7 grid={'NOISY' if args.noisy else 'CLEAN'} | cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f})"
    )
    print("Green spheres = flat, Red/Orange = step UP, Blue/Cyan = drop DOWN. Close viewer to exit.")

    try:
        with mujoco.viewer.launch_passive(m, d) as viewer:
            step_idx = 0
            last_hud_t = -1.0
            while viewer.is_running():
                loop_start = time.time()

                q_b = d.qpos[3:7]
                scan_jit = compute_heightscan(
                    jnp.asarray(d.qpos[0:3], dtype=jnp.float32),
                    jnp.asarray(q_b, dtype=jnp.float32),
                    scan_off,
                    box_c,
                    box_h,
                    box_z,
                    xy_jitter=ep_xy_jit if args.noisy else None,
                )
                if args.noisy:
                    rng, k_n = jax.random.split(rng)
                    scan_arr = np.asarray(add_lidar_noise(scan_jit, k_n, ep_z_bias, noise_scale=1.0))
                else:
                    scan_arr = np.asarray(scan_jit)

                if act_fn is not None:
                    frame = np.clip(
                        np.concatenate(
                            [
                                _quat_rot_inv_np(q_b, np.array([0.0, 0.0, -1.0], dtype=np.float32)),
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
                        parts.append(scan_arr.astype(np.float32))
                    obs = np.concatenate(parts, axis=0)
                    norm_obs = np.clip((obs - rms_mean) / rms_std, -10.0, 10.0)
                    raw_act = np.asarray(act_fn(jnp.asarray(norm_obs)), dtype=np.float32)
                    act = action_alpha * raw_act + (1.0 - action_alpha) * last_action
                    d.ctrl[:] = q_nom + action_scale * act
                    last_action = act

                for _ in range(10):
                    mujoco.mj_step(m, d)
                step_idx += 1

                # Update LiDAR rays + 9x7 heightscan overlays at 10 Hz (every 5 policy steps)
                if step_idx % 5 == 1:
                    pnt = d.site_xpos[lidar_site_id].astype(np.float64)
                    rot = d.site_xmat[lidar_site_id].reshape(3, 3)
                    vec_world = (local_rays @ rot.T).astype(np.float64)
                    mujoco.mj_multiRay(
                        m,
                        d,
                        pnt,
                        vec_world.reshape(-1),
                        geomgroup,
                        True,
                        -1,
                        geomid_buf,
                        dist_buf,
                        None,
                        nray,
                        8.0,
                    )

                    valid_idx = np.where(dist_buf > 0.0)[0]
                    yaw = _quat_to_yaw_np(d.qpos[3:7])
                    cy, sy_rot = np.cos(yaw), np.sin(yaw)

                    with viewer.lock():
                        max_g = viewer.user_scn.maxgeom
                        g_i = 0

                        if not args.no_grid:
                            for idx_cell in range(len(scan_off_np)):
                                if g_i >= max_g:
                                    break
                                ox, oy = scan_off_np[idx_cell]
                                wx = float(d.qpos[0] + cy * ox - sy_rot * oy)
                                wy = float(d.qpos[1] + sy_rot * ox + cy * oy)
                                h_ij = float(scan_arr[idx_cell])
                                wz_disp = float(d.qpos[2] - NOMINAL_BASE_Z - h_ij + 0.015)
                                mujoco.mjv_initGeom(
                                    viewer.user_scn.geoms[g_i],
                                    mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.028, 0.028, 0.028], dtype=np.float64),
                                    np.array([wx, wy, wz_disp], dtype=np.float64),
                                    eye_mat,
                                    _scan_cell_to_rgba(h_ij),
                                )
                                g_i += 1

                        if not args.no_lidar:
                            for r_idx in valid_idx:
                                if g_i >= max_g:
                                    break
                                hit_pt = pnt + dist_buf[r_idx] * vec_world[r_idx]
                                mujoco.mjv_initGeom(
                                    viewer.user_scn.geoms[g_i],
                                    mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.015, 0.015, 0.015], dtype=np.float64),
                                    hit_pt.astype(np.float64),
                                    eye_mat,
                                    _height_to_rgba(float(hit_pt[2])),
                                )
                                g_i += 1

                        if not args.no_rays:
                            for r_idx in valid_idx:
                                if g_i >= max_g:
                                    break
                                if not beam_mask[r_idx]:
                                    continue
                                hit_pt = pnt + dist_buf[r_idx] * vec_world[r_idx]
                                mujoco.mjv_initGeom(
                                    viewer.user_scn.geoms[g_i],
                                    mujoco.mjtGeom.mjGEOM_LINE,
                                    np.zeros(3, dtype=np.float64),
                                    np.zeros(3, dtype=np.float64),
                                    eye_mat,
                                    beam_rgba,
                                )
                                mujoco.mjv_connector(
                                    viewer.user_scn.geoms[g_i],
                                    mujoco.mjtGeom.mjGEOM_LINE,
                                    1.8,
                                    pnt,
                                    hit_pt.astype(np.float64),
                                )
                                g_i += 1

                        viewer.user_scn.ngeom = g_i

                    sim_t = step_idx * 0.02
                    if sim_t - last_hud_t >= 1.5:
                        last_hud_t = sim_t
                        # Display cm relative to base floor: +16 = +16 cm step UP, -16 = drop DOWN
                        cm_grid = np.rint(-scan_arr.reshape(SCAN_NX, SCAN_NY) * 100.0).astype(int)
                        print(
                            f"\n[t={sim_t:5.1f}s] pos=({d.qpos[0]:.2f}, {d.qpos[1]:.2f}, {d.qpos[2]:.2f}m) "
                            f"yaw={np.degrees(yaw):+.1f}deg | LiDAR hits={len(valid_idx)}/{nray} | "
                            f"9x7 elevation (cm, front at top):"
                        )
                        for row in range(SCAN_NX - 1, -1, -1):
                            vals = " ".join(f"{cm_grid[row, col]:+4d}" for col in range(SCAN_NY))
                            tag = " <-- FRONT" if row == SCAN_NX - 1 else (" <-- REAR" if row == 0 else "")
                            print(f"  {vals}{tag}")

                viewer.sync()
                rem = 0.02 - (time.time() - loop_start)
                if rem > 0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
