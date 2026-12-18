"""Evaluate a trained Morpho-V2 policy deterministically in the CPU MuJoCo viewer.

Run manually with:
    python -m morpho_v2.scripts.eval_policy
Or test a specific command:
    python -m morpho_v2.scripts.eval_policy --vx 0.8 --vy 0.0 --wz 0.0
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
    AsymmetricHeteroGNNActorCritic,
    AsymmetricMLPActorCritic,
    StaticGraphSpec,
    TBLogger,
    load_checkpoint,
)


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """World-to-body rotation for MuJoCo quaternion [w, x, y, z]."""
    w = q[0]
    u = -q[1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_to_euler_xyz_np(q: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternion [w, x, y, z] to [roll, pitch, yaw] in degrees."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.degrees(np.array([roll, pitch, yaw], dtype=np.float32))


def scheduled_command(t_sec: float) -> Tuple[str, np.ndarray]:
    """15-second repeating demo sequence covering all locomotion modes."""
    phase = t_sec % 15.0
    if phase < 3.0:
        return "FORWARD", np.array([0.8, 0.0, 0.0], dtype=np.float32)
    if phase < 6.0:
        return "STRAFE_L", np.array([0.0, 0.4, 0.0], dtype=np.float32)
    if phase < 9.0:
        return "TURN_CCW", np.array([0.0, 0.0, 0.8], dtype=np.float32)
    if phase < 12.0:
        return "BACKWARD", np.array([-0.4, 0.0, 0.0], dtype=np.float32)
    return "STAND", np.array([0.0, 0.0, 0.0], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained ANYmal-C policy in viewer")
    parser.add_argument("--checkpoint", type=str, default="morpho_v2/checkpoints/flat_mlp/best.pkl")
    parser.add_argument("--vx", type=float, default=None)
    parser.add_argument("--vy", type=float, default=None)
    parser.add_argument("--wz", type=float, default=None)
    parser.add_argument("--tb-dir", type=str, default=None, help="Optional TensorBoard log dir for 50 Hz curves")
    parser.add_argument(
        "--push",
        action="store_true",
        help="Apply periodic external XY velocity shoves to test push recovery",
    )
    parser.add_argument("--push-vel", type=float, default=0.6, help="Push impulse magnitude in m/s")
    parser.add_argument("--push-interval", type=float, default=4.0, help="Seconds between pushes")
    args = parser.parse_args()

    ckpt = load_checkpoint(args.checkpoint)
    env_cfg = ckpt["env_cfg"]
    model_cfg = ckpt["model_cfg"]

    m = mujoco.MjModel.from_xml_path(env_cfg["xml_path"])
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q_nom = d.qpos[7:].copy().astype(np.float32)
    d.ctrl[:] = q_nom
    mujoco.mj_forward(m, d)

    decimation = int(env_cfg["decimation"])
    action_scale = float(env_cfg["action_scale"])
    action_clip = float(env_cfg.get("action_clip", 1.0))
    action_filter_alpha = float(env_cfg.get("action_filter_alpha", 1.0))
    history_len = int(env_cfg["history_len"])
    control_dt = float(m.opt.timestep) * decimation

    if model_cfg.get("arch") == "asymmetric_heterognn":
        graph = StaticGraphSpec.from_dict(model_cfg["graph"])
        model = AsymmetricHeteroGNNActorCritic(
            graph=graph,
            history_len=int(model_cfg["history_len"]),
            d_model=int(model_cfg["d_model"]),
            num_heads=int(model_cfg["num_heads"]),
            num_layers=int(model_cfg["num_layers"]),
            critic_hidden=tuple(model_cfg["critic_hidden"]),
        )
    else:
        model = AsymmetricMLPActorCritic(
            action_dim=int(model_cfg["action_dim"]),
            actor_hidden=tuple(model_cfg["actor_hidden"]),
            critic_hidden=tuple(model_cfg["critic_hidden"]),
        )
    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    rms_mean = np.asarray(ckpt["actor_rms"]["mean"], dtype=np.float32)
    rms_std = np.sqrt(np.maximum(np.asarray(ckpt["actor_rms"]["var"], dtype=np.float32), 1e-4))

    @jax.jit
    def act_deterministic(norm_obs: jax.Array) -> jax.Array:
        mean, _ = model.apply(params, norm_obs, method=model.act)
        return jnp.clip(mean, -action_clip, action_clip)

    def build_frame(last_act: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = d.qpos[3:7]
        g_b = quat_rotate_inv_np(q, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        lin_vel_b = quat_rotate_inv_np(q, d.qvel[0:3])
        ang_vel_b = d.qvel[3:6]
        frame = np.concatenate(
            [
                g_b,
                ang_vel_b * 0.25,
                d.qpos[7:] - q_nom,
                d.qvel[6:] * 0.05,
                last_act,
            ],
            axis=0,
        ).astype(np.float32)
        return np.clip(frame, -20.0, 20.0), lin_vel_b, ang_vel_b

    last_action = np.zeros(12, dtype=np.float32)
    init_frame, _, _ = build_frame(last_action)
    history = np.repeat(init_frame[None, :], history_len, axis=0)

    # Warm up JIT before opening viewer
    _ = np.asarray(act_deterministic(jnp.zeros((history_len * 42 + 3,), dtype=jnp.float32)))

    fixed_cmd = None
    if args.vx is not None or args.vy is not None or args.wz is not None:
        fixed_cmd = np.array(
            [args.vx or 0.0, args.vy or 0.0, args.wz or 0.0], dtype=np.float32
        )

    foot_geom_ids = []
    for body_name in ("LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"):
        b_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        for g in range(m.ngeom):
            if (
                m.geom_bodyid[g] == b_id
                and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                and m.geom_group[g] == 3
            ):
                foot_geom_ids.append(g)
                break

    print(
        f"Loaded {args.checkpoint} (trained {ckpt.get('env_steps', 0):,} steps). "
        "Close MuJoCo viewer to exit."
    )

    tb = TBLogger(args.tb_dir, enabled=args.tb_dir is not None)
    try:
        try:
            with mujoco.viewer.launch_passive(m, d) as viewer:
                sim_t = 0.0
                step_idx = 0
                last_log_t = -1.0
                push_idx = 0
                push_dirs = np.array(
                    [
                        [0.0, 1.0],
                        [0.0, -1.0],
                        [1.0, 0.0],
                        [-1.0, 0.0],
                        [0.7071, 0.7071],
                        [-0.7071, -0.7071],
                    ],
                    dtype=np.float32,
                )
                push_every = max(1, int(round(args.push_interval / control_dt)))
                while viewer.is_running():
                    loop_start = time.time()

                    if args.push and step_idx > 0 and (step_idx % push_every == 0):
                        dv = args.push_vel * push_dirs[push_idx % len(push_dirs)]
                        d.qvel[0] += dv[0]
                        d.qvel[1] += dv[1]
                        push_idx += 1
                        print(f"[PUSH t={sim_t:5.1f}s] dv=({dv[0]:+.2f}, {dv[1]:+.2f}) m/s")

                    if fixed_cmd is not None:
                        mode, cmd = "FIXED", fixed_cmd
                    else:
                        mode, cmd = scheduled_command(sim_t)

                    frame, lin_vel_b, ang_vel_b = build_frame(last_action)
                    history = np.concatenate([frame[None, :], history[:-1]], axis=0)
                    obs = np.concatenate([history.reshape(-1), cmd], axis=0)
                    norm_obs = np.clip((obs - rms_mean) / rms_std, -10.0, 10.0)

                    raw_action = np.asarray(act_deterministic(jnp.asarray(norm_obs)), dtype=np.float32)
                    action = (
                        action_filter_alpha * raw_action
                        + (1.0 - action_filter_alpha) * last_action
                    )
                    d.ctrl[:] = q_nom + action_scale * action
                    last_action = action

                    for _ in range(decimation):
                        mujoco.mj_step(m, d)
                    sim_t += control_dt
                    step_idx += 1
                    viewer.sync()

                    if tb.active:
                        q_post = d.qpos[3:7]
                        euler_deg = quat_to_euler_xyz_np(q_post)
                        lv_post = quat_rotate_inv_np(q_post, d.qvel[0:3])
                        av_post = d.qvel[3:6]
                        foot_z = (
                            d.geom_xpos[foot_geom_ids, 2]
                            if len(foot_geom_ids) == 4
                            else np.zeros(4, dtype=np.float32)
                        )
                        tb.log_eval_step(
                            step_idx,
                            {
                                "pos_x": d.qpos[0],
                                "pos_y": d.qpos[1],
                                "pos_z": d.qpos[2],
                                "quat_w": q_post[0],
                                "quat_x": q_post[1],
                                "quat_y": q_post[2],
                                "quat_z": q_post[3],
                                "roll_deg": euler_deg[0],
                                "pitch_deg": euler_deg[1],
                                "yaw_deg": euler_deg[2],
                                "vx": lv_post[0],
                                "vy": lv_post[1],
                                "vz": lv_post[2],
                                "wx": av_post[0],
                                "wy": av_post[1],
                                "wz": av_post[2],
                                "cmd_vx": cmd[0],
                                "cmd_vy": cmd[1],
                                "cmd_wz": cmd[2],
                                "q_pos": d.qpos[7:],
                                "torques": d.actuator_force,
                                "actions": action,
                                "foot_z": foot_z,
                            },
                        )

                    if sim_t - last_log_t >= 1.0:
                        last_log_t = sim_t
                        print(
                            f"t={sim_t:5.1f}s [{mode:8s}] | "
                            f"cmd=({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f}) | "
                            f"act=({lin_vel_b[0]:+.2f}, {lin_vel_b[1]:+.2f}, {ang_vel_b[2]:+.2f}) | "
                            f"z={d.qpos[2]:.3f}m"
                        )

                    rem = control_dt - (time.time() - loop_start)
                    if rem > 0:
                        time.sleep(rem)
        except KeyboardInterrupt:
            pass
    finally:
        tb.close()


if __name__ == "__main__":
    main()
