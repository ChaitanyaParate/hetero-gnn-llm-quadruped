"""Pure-RL flat-ground locomotion environment for ANYmal-C in MuJoCo MJX.

Uses Option B (Asymmetric Actor-Critic):
- Actor observation (129-D): 3-step proprioceptive history (no base linear velocity)
  + velocity command (vx*, vy*, wz*).
- Critic observation (137-D): actor_obs + privileged base linear velocity, base height
  offset, and ground-truth foot contact booleans.
"""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from mujoco import mjx


def quat_rotate_inv(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate 3D vector `v` from world frame to body frame using MuJoCo quat [w, x, y, z]."""
    w = q[0]
    u = -q[1:4]  # Conjugate for inverse rotation (world -> body)
    t = 2.0 * jnp.cross(u, v)
    return v + w * t + jnp.cross(u, t)


def yaw_to_quat(yaw: jax.Array) -> jax.Array:
    """Convert planar yaw angle (rad) to MuJoCo unit quaternion [w, x, y, z]."""
    half = 0.5 * yaw
    return jnp.array([jnp.cos(half), 0.0, 0.0, jnp.sin(half)], dtype=jnp.float32)


def quat_to_euler_xyz(q: jax.Array) -> jax.Array:
    """Convert MuJoCo quaternion [w, x, y, z] to [roll, pitch, yaw] in radians."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    roll = jnp.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = jnp.arcsin(jnp.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return jnp.array([roll, pitch, yaw], dtype=jnp.float32)


@struct.dataclass
class EnvConfig:
    """Hyperparameters and reward weights for flat-ground ANYmal-C Pure-RL."""

    xml_path: str = "morpho_v2/assets/anybotics_anymal_c/scene_v2.xml"
    decimation: int = 10  # 500 Hz physics / 10 = 50 Hz policy
    episode_length: int = 1000  # 20.0 s at 50 Hz
    action_scale: float = 0.5  # ctrl = q_nom + action_scale * action
    action_clip: float = 2.5  # Allow |KFE| up to ~2.0 rad for swing/stair clearance
    action_filter_alpha: float = 0.6  # 1st-order EMA LPF at 50 Hz (~12 Hz cutoff)
    history_len: int = 3
    cmd_resample_steps: int = 250  # Resample target command every 5.0 s
    stand_prob: float = 0.15  # Probability of zero-velocity stand command

    # Velocity command ranges (m/s, m/s, rad/s)
    lin_vel_x: Tuple[float, float] = (-0.9, 1.2)
    lin_vel_y: Tuple[float, float] = (-0.5, 0.5)
    ang_vel_z: Tuple[float, float] = (-1.0, 1.0)

    # Day 4: Domain randomization & external velocity pushes
    enable_dr: bool = False
    dr_friction_range: Tuple[float, float] = (0.4, 1.4)
    dr_mass_scale_range: Tuple[float, float] = (0.85, 1.15)
    dr_kp_scale_range: Tuple[float, float] = (0.85, 1.15)
    enable_pushes: bool = False
    push_interval_steps: int = 300  # ~6.0 s at 50 Hz
    push_max_vel_xy: float = 0.6  # m/s world XY impulse
    push_max_ang_z: float = 0.3  # rad/s yaw impulse

    # Foot geometry & termination thresholds
    foot_contact_z_thresh: float = 0.038  # 0.03 m foot sphere radius + 0.008 m tol
    target_base_height: float = 0.49
    target_haa_inward: float = 0.06  # Tuck hips slightly inward (LF/LH=-0.06, RF/RH=+0.06)
    target_hfe_crouch: float = 0.68  # Athletic crouch hip pitch (LF/RF=+0.68, LH/RH=-0.68)
    target_kfe_crouch: float = 1.15  # Athletic crouch knee bend (LF/RF=-1.15, LH/RH=+1.15)
    target_swing_foot_z: float = 0.13  # 0.03 m radius + 0.10 m foot clearance
    min_base_height: float = 0.30
    max_tilt_gz: float = -0.5  # cos(60 deg) = 0.5 -> g_b[2] > -0.5 means >60 deg tilt

    # Observation noise (0.0 for Day 2 baseline; increased on Day 4 for DR)
    obs_noise_scale: float = 0.0

    # Reward weights (per-leg air-time & clearance + anti-hopping symmetric diagonal trot)
    only_positive_rewards: bool = True
    w_track_lin_vel: float = 2.5
    w_track_ang_vel: float = 1.2
    w_feet_air_time_per_leg: Tuple[float, float, float, float] = (3.0, 3.0, 3.0, 3.0)
    w_foot_clearance_per_leg: Tuple[float, float, float, float] = (1.2, 1.2, 1.2, 1.2)
    w_trot_gait: float = 0.8
    w_airborne: float = -2.0
    w_duty_sym: float = -8.0
    w_lift_sym: float = -400.0
    w_long_air: float = -2.0
    w_stuck: float = -0.5
    w_hip_pos: float = -2.5
    w_base_height: float = -20.0
    w_lin_vel_z: float = -4.0
    w_ang_vel_xy: float = -0.05
    w_orientation: float = -3.0
    w_torques: float = -2.0e-5
    w_action_rate: float = -0.10
    w_action_smooth2: float = -0.05
    w_dof_acc: float = -1.0e-6
    w_dof_vel: float = -1.5e-3
    w_dof_pos_dev: float = -0.08
    w_stand_still: float = -1.5
    w_feet_slip: float = -0.25


@struct.dataclass
class EnvState:
    """Vectorizable MJX environment state."""

    data: mjx.Data
    actor_obs: jax.Array
    critic_obs: jax.Array
    terminal_critic_obs: jax.Array
    reward: jax.Array
    done: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    last_action: jax.Array
    proprio_history: jax.Array
    command: jax.Array
    feet_air_time: jax.Array
    prev_contact: jax.Array
    prev_foot_pos: jax.Array
    duty_ema: jax.Array
    foot_z_ema: jax.Array
    step_count: jax.Array
    dr_friction: jax.Array
    dr_mass_scale: jax.Array
    dr_kp_scale: jax.Array
    next_push_step: jax.Array
    rng: jax.Array
    metrics: Dict[str, jax.Array]


class AnymalEnv:
    """Pure-JAX MuJoCo MJX environment for ANYmal-C flat-ground locomotion."""

    SHANK_ORDER = ("LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK")
    SINGLE_PROPRIO_DIM = 42  # g_b(3) + ang_vel_b(3) + dq(12) + qdot(12) + prev_act(12)
    PRIVILEGED_DIM = 8  # lin_vel_b(3) + (base_z - 0.53)(1) + contact(4)

    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg if cfg is not None else EnvConfig()

        self.mj_model = mujoco.MjModel.from_xml_path(self.cfg.xml_path)
        if self.mj_model.nu != 12:
            raise ValueError(f"Expected 12 actuators for ANYmal-C, got {self.mj_model.nu}")
        if not np.isclose(self.mj_model.opt.timestep, 0.002):
            raise ValueError(
                f"Expected physics dt=0.002 s, got {self.mj_model.opt.timestep}"
            )
        if self.mj_model.nkey < 1:
            raise ValueError("Expected 'standing' keyframe at index 0 in MJCF.")

        # Extract standing keyframe as nominal reference pose
        mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_resetDataKeyframe(self.mj_model, mj_data, 0)
        mj_data.ctrl[:] = mj_data.qpos[7:]
        mujoco.mj_forward(self.mj_model, mj_data)

        self._qpos0_np = mj_data.qpos.copy()
        self._q_nom_np = mj_data.qpos[7:].copy()
        self.qpos0 = jnp.asarray(self._qpos0_np, dtype=jnp.float32)
        self.q_nom = jnp.asarray(self._q_nom_np, dtype=jnp.float32)

        # Reward-only athletic crouch posture target (keeps obs/ctrl q_nom unchanged for --resume)
        haa = float(self.cfg.target_haa_inward)
        hfe = float(self.cfg.target_hfe_crouch)
        kfe = float(self.cfg.target_kfe_crouch)
        self.q_posture = jnp.array(
            [
                -haa, hfe, -kfe,   # LF
                haa, hfe, -kfe,    # RF
                -haa, -hfe, kfe,   # LH
                haa, -hfe, kfe,    # RH
            ],
            dtype=jnp.float32,
        )

        # Discover the 4 unnamed foot sphere geoms attached to each shank body
        foot_ids = []
        for body_name in self.SHANK_ORDER:
            body_id = mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name
            )
            if body_id < 0:
                raise ValueError(f"Body '{body_name}' not found in {self.cfg.xml_path}")
            matches = [
                g
                for g in range(self.mj_model.ngeom)
                if self.mj_model.geom_bodyid[g] == body_id
                and self.mj_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                and self.mj_model.geom_group[g] == 3
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected 1 collision sphere geom on {body_name}, found {matches}"
                )
            foot_ids.append(matches[0])

        self.foot_geom_ids = jnp.asarray(foot_ids, dtype=jnp.int32)
        self.foot_geom_ids_np = np.asarray(foot_ids, dtype=np.int32)

        self.mjx_model = mjx.put_model(self.mj_model)
        self._mjx_data_template = mjx.put_data(self.mj_model, mj_data)

    @property
    def control_dt(self) -> float:
        return float(self.mj_model.opt.timestep) * self.cfg.decimation

    @property
    def action_dim(self) -> int:
        return 12

    @property
    def actor_obs_dim(self) -> int:
        return self.cfg.history_len * self.SINGLE_PROPRIO_DIM + 3

    @property
    def critic_obs_dim(self) -> int:
        return self.actor_obs_dim + self.PRIVILEGED_DIM

    def _build_dr_model(
        self,
        dr_friction: jax.Array,
        dr_mass_scale: jax.Array,
        dr_kp_scale: jax.Array,
    ) -> mjx.Model:
        """Apply per-environment domain randomization to a shared mjx.Model."""
        if not self.cfg.enable_dr:
            return self.mjx_model

        # Foot spheres have priority=1 in anymal_c_v2.xml, so randomize both floor and feet
        geom_friction = (
            self.mjx_model.geom_friction.at[0, 0]
            .set(dr_friction)
            .at[self.foot_geom_ids, 0]
            .set(dr_friction)
        )
        body_mass = self.mjx_model.body_mass.at[1:].set(
            self.mjx_model.body_mass[1:] * dr_mass_scale
        )
        body_inertia = self.mjx_model.body_inertia.at[1:].set(
            self.mjx_model.body_inertia[1:] * dr_mass_scale
        )
        kp_new = self.mjx_model.actuator_gainprm[:, 0] * dr_kp_scale
        actuator_gainprm = self.mjx_model.actuator_gainprm.at[:, 0].set(kp_new)
        actuator_biasprm = self.mjx_model.actuator_biasprm.at[:, 1].set(-kp_new)
        return self.mjx_model.replace(
            geom_friction=geom_friction,
            body_mass=body_mass,
            body_inertia=body_inertia,
            actuator_gainprm=actuator_gainprm,
            actuator_biasprm=actuator_biasprm,
        )

    def _sample_command(self, rng: jax.Array) -> jax.Array:
        rng, k_mode, k_vx, k_vy, k_wz, k_bwd, k_fwd, k_str, k_trn, k_sgn = jax.random.split(
            rng, 10
        )
        u = jax.random.uniform(k_mode, ())
        p_stand = self.cfg.stand_prob  # 0.15

        vx = jax.random.uniform(
            k_vx, (), minval=self.cfg.lin_vel_x[0], maxval=self.cfg.lin_vel_x[1]
        )
        vy = jax.random.uniform(
            k_vy, (), minval=self.cfg.lin_vel_y[0], maxval=self.cfg.lin_vel_y[1]
        )
        wz = jax.random.uniform(
            k_wz, (), minval=self.cfg.ang_vel_z[0], maxval=self.cfg.ang_vel_z[1]
        )
        cmd_comb = jnp.array([vx, vy, wz], dtype=jnp.float32)
        is_tiny = (jnp.linalg.norm(cmd_comb[:2]) < 0.1) & (jnp.abs(cmd_comb[2]) < 0.1)
        cmd_comb = jnp.where(is_tiny, jnp.zeros(3, dtype=jnp.float32), cmd_comb)

        # Pure cardinal commands ensure backward, forward, strafe, and turn get dedicated samples
        bwd_vx = jax.random.uniform(k_bwd, (), minval=self.cfg.lin_vel_x[0], maxval=-0.25)
        cmd_bwd = jnp.array([bwd_vx, 0.0, 0.0], dtype=jnp.float32)

        fwd_vx = jax.random.uniform(k_fwd, (), minval=0.25, maxval=self.cfg.lin_vel_x[1])
        cmd_fwd = jnp.array([fwd_vx, 0.0, 0.0], dtype=jnp.float32)

        sign_s = jnp.where(jax.random.uniform(k_sgn, ()) < 0.5, -1.0, 1.0)
        max_vy = max(abs(self.cfg.lin_vel_y[0]), abs(self.cfg.lin_vel_y[1]))
        str_vy = sign_s * jax.random.uniform(k_str, (), minval=0.20, maxval=max_vy)
        cmd_str = jnp.array([0.0, str_vy, 0.0], dtype=jnp.float32)

        max_wz = max(abs(self.cfg.ang_vel_z[0]), abs(self.cfg.ang_vel_z[1]))
        trn_wz = sign_s * jax.random.uniform(k_trn, (), minval=0.30, maxval=max_wz)
        cmd_trn = jnp.array([0.0, 0.0, trn_wz], dtype=jnp.float32)

        cmd = cmd_comb
        cmd = jnp.where(u < 0.55, cmd_trn, cmd)
        cmd = jnp.where(u < 0.46, cmd_str, cmd)
        cmd = jnp.where(u < 0.37, cmd_fwd, cmd)
        cmd = jnp.where(u < 0.27, cmd_bwd, cmd)
        cmd = jnp.where(u < p_stand, jnp.zeros(3, dtype=jnp.float32), cmd)
        return cmd

    def _compute_kinematics_and_obs(
        self,
        data: mjx.Data,
        last_action: jax.Array,
        proprio_history: jax.Array,
        command: jax.Array,
        rng: jax.Array,
    ) -> Tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        base_quat = data.qpos[3:7]
        # Freejoint qvel[0:3] is world linear velocity; qvel[3:6] is already body-frame angular vel
        lin_vel_b = quat_rotate_inv(base_quat, data.qvel[0:3])
        ang_vel_b = data.qvel[3:6]
        g_world = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
        g_b = quat_rotate_inv(base_quat, g_world)

        q_offset = data.qpos[7:] - self.q_nom
        q_dot = data.qvel[6:]

        frame = jnp.concatenate(
            [
                g_b,
                ang_vel_b * 0.25,
                q_offset,
                q_dot * 0.05,
                last_action,
            ],
            axis=0,
        )

        if self.cfg.obs_noise_scale > 0.0:
            noise_stds = jnp.concatenate(
                [
                    jnp.full((3,), 0.05),
                    jnp.full((3,), 0.05),
                    jnp.full((12,), 0.01),
                    jnp.full((12,), 0.075),
                    jnp.zeros((12,)),
                ]
            )
            noise = jax.random.normal(rng, frame.shape) * noise_stds * self.cfg.obs_noise_scale
            frame = frame + noise

        # Clip observation frame to guard against single-step contact velocity spikes
        frame = jnp.clip(frame, -20.0, 20.0)

        # Shift history: newest frame at index 0
        new_history = jnp.concatenate([frame[None, :], proprio_history[:-1]], axis=0)
        actor_obs = jnp.concatenate([new_history.reshape(-1), command], axis=0)

        foot_pos = data.geom_xpos[self.foot_geom_ids]
        contact = foot_pos[:, 2] <= self.cfg.foot_contact_z_thresh

        privileged = jnp.concatenate(
            [
                lin_vel_b,
                jnp.array([data.qpos[2] - 0.53], dtype=jnp.float32),
                contact.astype(jnp.float32),
            ],
            axis=0,
        )
        privileged = jnp.clip(privileged, -20.0, 20.0)
        critic_obs = jnp.concatenate([actor_obs, privileged], axis=0)

        return (
            actor_obs,
            critic_obs,
            new_history,
            g_b,
            lin_vel_b,
            ang_vel_b,
            foot_pos,
            contact,
        )

    def reset(self, rng: jax.Array) -> EnvState:
        """Reset a single ANYmal-C environment to standing pose with random yaw."""
        rng, k_yaw, k_q, k_cmd, k_obs, k_dr_f, k_dr_m, k_dr_kp, k_push = jax.random.split(
            rng, 9
        )

        if self.cfg.enable_dr:
            dr_friction = jax.random.uniform(
                k_dr_f,
                (),
                minval=self.cfg.dr_friction_range[0],
                maxval=self.cfg.dr_friction_range[1],
                dtype=jnp.float32,
            )
            dr_mass_scale = jax.random.uniform(
                k_dr_m,
                (),
                minval=self.cfg.dr_mass_scale_range[0],
                maxval=self.cfg.dr_mass_scale_range[1],
                dtype=jnp.float32,
            )
            dr_kp_scale = jax.random.uniform(
                k_dr_kp,
                (12,),
                minval=self.cfg.dr_kp_scale_range[0],
                maxval=self.cfg.dr_kp_scale_range[1],
                dtype=jnp.float32,
            )
        else:
            dr_friction = jnp.float32(0.8)
            dr_mass_scale = jnp.float32(1.0)
            dr_kp_scale = jnp.ones(12, dtype=jnp.float32)

        next_push_step = jax.random.randint(
            k_push,
            (),
            minval=max(50, self.cfg.push_interval_steps // 2),
            maxval=max(51, self.cfg.push_interval_steps + 1),
            dtype=jnp.int32,
        )

        mjx_model = self._build_dr_model(dr_friction, dr_mass_scale, dr_kp_scale)

        yaw = jax.random.uniform(k_yaw, (), minval=-jnp.pi, maxval=jnp.pi)
        q_pert = jax.random.uniform(k_q, (12,), minval=-0.05, maxval=0.05)

        qpos = self.qpos0.at[3:7].set(yaw_to_quat(yaw))
        qpos = qpos.at[7:].set(self.q_nom + q_pert)
        qvel = jnp.zeros(self.mj_model.nv, dtype=jnp.float32)
        ctrl = self.q_nom

        data = self._mjx_data_template.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(mjx_model, data)

        last_action = jnp.zeros(12, dtype=jnp.float32)
        command = self._sample_command(k_cmd)
        empty_hist = jnp.zeros((self.cfg.history_len, self.SINGLE_PROPRIO_DIM), dtype=jnp.float32)

        actor_obs, critic_obs, history, _, _, _, foot_pos, contact = (
            self._compute_kinematics_and_obs(data, last_action, empty_hist, command, k_obs)
        )
        # Fill initial history with 3 identical initial frames (avoid startup zero-frame spike)
        history = jnp.repeat(history[0:1], self.cfg.history_len, axis=0)
        actor_obs = jnp.concatenate([history.reshape(-1), command], axis=0)
        critic_obs = jnp.concatenate(
            [actor_obs, critic_obs[self.actor_obs_dim :]], axis=0
        )

        zero_f = jnp.float32(0.0)
        zero_12 = jnp.zeros(12, dtype=jnp.float32)
        zero_4 = jnp.zeros(4, dtype=jnp.float32)
        rad2deg = jnp.float32(180.0 / jnp.pi)
        euler = quat_to_euler_xyz(data.qpos[3:7])
        metrics = {
            "track_lin_vel": zero_f,
            "track_ang_vel": zero_f,
            "feet_air_time": zero_f,
            "foot_clearance": zero_f,
            "trot_gait": zero_f,
            "pen_airborne": zero_f,
            "pen_base_height": zero_f,
            "pen_lin_vel_z": zero_f,
            "pen_ang_vel_xy": zero_f,
            "pen_orientation": zero_f,
            "pen_torques": zero_f,
            "pen_action_rate": zero_f,
            "pen_action_smooth2": zero_f,
            "pen_dof_acc": zero_f,
            "pen_dof_vel": zero_f,
            "pen_dof_pos_dev": zero_f,
            "pen_stand_still": zero_f,
            "pen_feet_slip": zero_f,
            "pen_long_air": zero_f,
            "pen_stuck": zero_f,
            "pen_hip_pos": zero_f,
            "pen_duty_sym": zero_f,
            "pen_lift_sym": zero_f,
            "reward_raw": zero_f,
            "lin_vel_err": zero_f,
            "ang_vel_err": zero_f,
            "pos_x": data.qpos[0],
            "pos_y": data.qpos[1],
            "base_z": data.qpos[2],
            "disp_xy": jnp.linalg.norm(data.qpos[0:2]),
            "quat_w": data.qpos[3],
            "quat_x": data.qpos[4],
            "quat_y": data.qpos[5],
            "quat_z": data.qpos[6],
            "roll_deg": euler[0] * rad2deg,
            "pitch_deg": euler[1] * rad2deg,
            "yaw_deg": euler[2] * rad2deg,
            "abs_roll_deg": jnp.abs(euler[0]) * rad2deg,
            "abs_pitch_deg": jnp.abs(euler[1]) * rad2deg,
            "gravity_bx": actor_obs[0],
            "gravity_by": actor_obs[1],
            "gravity_bz": actor_obs[2],
            "actual_vx": zero_f,
            "actual_vy": zero_f,
            "actual_vz": zero_f,
            "actual_wx": zero_f,
            "actual_wy": zero_f,
            "actual_wz": zero_f,
            "cmd_vx": command[0],
            "cmd_vy": command[1],
            "cmd_wz": command[2],
            "err_vx": zero_f,
            "err_vy": zero_f,
            "err_wz": zero_f,
            "torque_max": zero_f,
            "q_pos": data.qpos[7:].astype(jnp.float32),
            "q_off_abs": jnp.abs(data.qpos[7:] - self.q_nom),
            "q_dot_abs": zero_12,
            "torque_abs": zero_12,
            "action_abs": zero_12,
            "foot_z": foot_pos[:, 2].astype(jnp.float32),
            "foot_contact": contact.astype(jnp.float32),
            "foot_slip": zero_4,
            "foot_air_time_leg": zero_4,
            "foot_clearance_leg": zero_4,
        }

        return EnvState(
            data=data,
            actor_obs=actor_obs,
            critic_obs=critic_obs,
            terminal_critic_obs=critic_obs,
            reward=zero_f,
            done=zero_f,
            terminated=zero_f,
            truncated=zero_f,
            last_action=last_action,
            proprio_history=history,
            command=command,
            feet_air_time=jnp.zeros(4, dtype=jnp.float32),
            prev_contact=contact,
            prev_foot_pos=foot_pos,
            duty_ema=jnp.full(4, 0.5, dtype=jnp.float32),
            foot_z_ema=jnp.full(4, 0.05, dtype=jnp.float32),
            step_count=jnp.int32(0),
            dr_friction=dr_friction,
            dr_mass_scale=dr_mass_scale,
            dr_kp_scale=dr_kp_scale,
            next_push_step=next_push_step,
            rng=rng,
            metrics=metrics,
        )

    def step(self, state: EnvState, action: jax.Array) -> EnvState:
        """Advance one 50 Hz policy step (10 x 500 Hz MJX physics substeps)."""
        rng, k_obs, k_cmd, k_reset, k_push_v, k_push_dt = jax.random.split(state.rng, 6)

        mjx_model = self._build_dr_model(
            state.dr_friction, state.dr_mass_scale, state.dr_kp_scale
        )

        prev_qdot = state.data.qvel[6:]
        prev2_action = state.proprio_history[1, 30:42]

        raw_action = jnp.clip(action, -self.cfg.action_clip, self.cfg.action_clip)
        alpha = self.cfg.action_filter_alpha
        filtered_action = alpha * raw_action + (1.0 - alpha) * state.last_action
        ctrl = self.q_nom + self.cfg.action_scale * filtered_action
        data = state.data.replace(ctrl=ctrl)

        if self.cfg.enable_pushes:
            do_push = (state.step_count > 0) & (state.step_count == state.next_push_step)
            dv_xy = jax.random.uniform(
                k_push_v,
                (2,),
                minval=-self.cfg.push_max_vel_xy,
                maxval=self.cfg.push_max_vel_xy,
            )
            dw_z = jax.random.uniform(
                k_push_dt,
                (),
                minval=-self.cfg.push_max_ang_z,
                maxval=self.cfg.push_max_ang_z,
            )
            pushed_qvel = (
                data.qvel.at[0:2]
                .add(jnp.where(do_push, dv_xy, 0.0))
                .at[5]
                .add(jnp.where(do_push, dw_z, 0.0))
            )
            data = data.replace(qvel=pushed_qvel)
            next_push_step = jnp.where(
                do_push,
                state.next_push_step + self.cfg.push_interval_steps,
                state.next_push_step,
            )
        else:
            next_push_step = state.next_push_step

        data = jax.lax.fori_loop(
            0,
            self.cfg.decimation,
            lambda _, d: mjx.step(mjx_model, d),
            data,
        )

        (
            next_actor_obs,
            next_critic_obs,
            next_history,
            g_b,
            lin_vel_b,
            ang_vel_b,
            foot_pos,
            contact,
        ) = self._compute_kinematics_and_obs(
            data, filtered_action, state.proprio_history, state.command, k_obs
        )

        # --- Reward terms (Rudin et al. style) ---
        lin_vel_err_sq = jnp.sum(jnp.square(lin_vel_b[:2] - state.command[:2]))
        ang_vel_err_sq = jnp.square(ang_vel_b[2] - state.command[2])

        r_track_lin = jnp.exp(-lin_vel_err_sq / 0.25)
        r_track_ang = jnp.exp(-ang_vel_err_sq / 0.25)

        # Debounced foot contact & horizontal swing speed (computed upfront for clearance)
        cfg = self.cfg
        contact_filt = contact | state.prev_contact
        first_contact = (state.feet_air_time > 0.0) & contact_filt
        air_time = state.feet_air_time + self.control_dt
        moving = (jnp.linalg.norm(state.command[:2]) + jnp.abs(state.command[2])) > 0.1
        foot_vel_xy = (foot_pos[:, :2] - state.prev_foot_pos[:, :2]) / self.control_dt
        foot_speed_xy = jnp.linalg.norm(foot_vel_xy, axis=-1)

        n_contacts = jnp.sum(contact_filt.astype(jnp.float32))
        no_flight = (n_contacts >= 1.0).astype(jnp.float32)

        # Per-leg air-time bonus (0.10s - 0.40s swings; gated by no_flight to kill hopping)
        w_air_leg = jnp.asarray(cfg.w_feet_air_time_per_leg, dtype=jnp.float32)
        air_term = jnp.clip(air_time - 0.10, 0.0, 0.30)
        air_rew_per_leg = (
            w_air_leg
            * air_term
            * first_contact.astype(jnp.float32)
            * moving.astype(jnp.float32)
            * no_flight
        )
        r_air_time_weighted = jnp.sum(air_rew_per_leg)
        next_air_time = jnp.where(contact_filt, 0.0, air_time)

        # Per-leg un-hackable foot clearance (swing-active & speed-gated -> zero if dangling)
        w_clr_leg = jnp.asarray(cfg.w_foot_clearance_per_leg, dtype=jnp.float32)
        swing_active = (~contact_filt) & (air_time < 0.35)
        clr_gauss = jnp.exp(
            -jnp.square(foot_pos[:, 2] - cfg.target_swing_foot_z) / (0.05 ** 2)
        )
        clearance_per_leg = (
            w_clr_leg
            * clr_gauss
            * jnp.minimum(foot_speed_xy, 1.0)
            * swing_active.astype(jnp.float32)
            * moving.astype(jnp.float32)
            * no_flight
        )
        r_foot_clearance_weighted = jnp.sum(clearance_per_leg)

        # Diagonal trot contact reward (LF+RH or RF+LH) & full-flight anti-hopping penalty
        diag_a = contact_filt[0] & contact_filt[3] & (~contact_filt[1]) & (~contact_filt[2])
        diag_b = contact_filt[1] & contact_filt[2] & (~contact_filt[0]) & (~contact_filt[3])
        r_trot_gait = (diag_a | diag_b).astype(jnp.float32) * moving.astype(jnp.float32)
        r_airborne = (n_contacts < 0.5).astype(jnp.float32)

        # Moving-average gait symmetry across all 4 legs (~1.0 s window at 50 Hz)
        next_duty_ema = 0.98 * state.duty_ema + 0.02 * contact_filt.astype(jnp.float32)
        next_foot_z_ema = 0.98 * state.foot_z_ema + 0.02 * jnp.clip(foot_pos[:, 2], 0.0, 0.25)
        r_duty_sym = (
            jnp.square(next_duty_ema[0] - next_duty_ema[1])
            + jnp.square(next_duty_ema[2] - next_duty_ema[3])
            + jnp.square(next_duty_ema[0] - next_duty_ema[3])
            + jnp.square(next_duty_ema[1] - next_duty_ema[2])
        ) * moving.astype(jnp.float32)
        mean_z_ema = jnp.mean(next_foot_z_ema)
        r_lift_sym = jnp.sum(jnp.square(next_foot_z_ema - mean_z_ema)) * moving.astype(
            jnp.float32
        )

        # Penalize dangling any foot in the air > 0.45 s (eliminates 3-legged tucking)
        r_long_air = jnp.sum(jnp.maximum(0.0, air_time - 0.45))

        # Penalize standing frozen when a clear linear velocity is commanded
        r_stuck = (
            (jnp.linalg.norm(lin_vel_b[:2]) < 0.08)
            & (jnp.linalg.norm(state.command[:2]) > 0.25)
        ).astype(jnp.float32)

        # Stability & smoothness penalties
        q_post_err = data.qpos[7:] - self.q_posture
        # Enforce full HAA tuck during forward/turn/stand; relax during lateral strafing
        strafe_scale = jnp.where(jnp.abs(state.command[1]) > 0.15, 0.4, 1.0)
        r_hip_pos = strafe_scale * jnp.sum(jnp.square(q_post_err[0::3]))
        r_base_height = jnp.square(data.qpos[2] - cfg.target_base_height)
        r_lin_vel_z = jnp.square(lin_vel_b[2])
        r_ang_vel_xy = jnp.sum(jnp.square(ang_vel_b[:2]))
        r_orientation = jnp.sum(jnp.square(g_b[:2]))
        r_torques = jnp.sum(jnp.square(data.actuator_force))
        r_action_rate = jnp.sum(jnp.square(raw_action - state.last_action))
        r_action_smooth2 = jnp.sum(
            jnp.square(filtered_action - 2.0 * state.last_action + prev2_action)
        )
        qddot = jnp.clip((data.qvel[6:] - prev_qdot) / self.control_dt, -2000.0, 2000.0)
        r_dof_acc = jnp.sum(jnp.square(qddot))
        r_dof_vel = jnp.sum(jnp.square(data.qvel[6:]))
        r_dof_pos_dev = jnp.sum(jnp.square(q_post_err[1::3])) + jnp.sum(
            jnp.square(q_post_err[2::3])
        )

        # Penalize joint motion when commanded to stand still
        is_stand_cmd = ~moving
        r_stand_still = jnp.sum(jnp.abs(q_post_err)) * is_stand_cmd.astype(jnp.float32)

        # Penalize horizontal foot slip while in ground contact
        per_foot_slip = foot_speed_xy * contact_filt.astype(jnp.float32)
        r_feet_slip = jnp.sum(
            jnp.sum(jnp.square(foot_vel_xy), axis=-1) * contact_filt.astype(jnp.float32)
        )

        reward_raw = (
            cfg.w_track_lin_vel * r_track_lin
            + cfg.w_track_ang_vel * r_track_ang
            + r_air_time_weighted
            + r_foot_clearance_weighted
            + cfg.w_trot_gait * r_trot_gait
            + cfg.w_airborne * r_airborne
            + cfg.w_base_height * r_base_height
            + cfg.w_lin_vel_z * r_lin_vel_z
            + cfg.w_ang_vel_xy * r_ang_vel_xy
            + cfg.w_orientation * r_orientation
            + cfg.w_torques * r_torques
            + cfg.w_action_rate * r_action_rate
            + cfg.w_action_smooth2 * r_action_smooth2
            + cfg.w_dof_acc * r_dof_acc
            + cfg.w_dof_vel * r_dof_vel
            + cfg.w_dof_pos_dev * r_dof_pos_dev
            + cfg.w_stand_still * r_stand_still
            + cfg.w_feet_slip * r_feet_slip
            + cfg.w_long_air * r_long_air
            + cfg.w_stuck * r_stuck
            + cfg.w_hip_pos * r_hip_pos
            + cfg.w_duty_sym * r_duty_sym
            + cfg.w_lift_sym * r_lift_sym
        ) * self.control_dt

        reward = jnp.maximum(0.0, reward_raw) if cfg.only_positive_rewards else reward_raw

        # --- Termination & truncation ---
        next_step = state.step_count + 1
        is_unstable = (
            (~jnp.all(jnp.isfinite(data.qpos)))
            | (~jnp.all(jnp.isfinite(data.qvel)))
            | jnp.any(jnp.abs(data.qvel) > 100.0)
            | (~jnp.isfinite(reward_raw))
        )
        fell = (data.qpos[2] < cfg.min_base_height) | (g_b[2] > cfg.max_tilt_gz)
        terminated_bool = fell | is_unstable
        truncated_bool = (next_step >= cfg.episode_length) & (~terminated_bool)
        done_bool = terminated_bool | truncated_bool

        # Resample command mid-episode every cmd_resample_steps
        resample = (next_step % cfg.cmd_resample_steps) == 0
        next_cmd = jnp.where(resample, self._sample_command(k_cmd), state.command)
        # Update trailing 3 command dims in actor_obs and critic_obs if command resampled
        next_actor_obs = next_actor_obs.at[-3:].set(next_cmd)
        next_critic_obs = next_critic_obs.at[self.actor_obs_dim - 3 : self.actor_obs_dim].set(
            next_cmd
        )

        # Clean unstable/NaN values from reward/obs/metrics before logging or bootstrapping
        reward = jnp.where(is_unstable, jnp.float32(0.0), reward)
        reward_raw_safe = jnp.where(is_unstable, jnp.float32(0.0), reward_raw)
        lin_vel_err_safe = jnp.where(is_unstable, jnp.float32(0.0), jnp.sqrt(lin_vel_err_sq))
        ang_vel_err_safe = jnp.where(is_unstable, jnp.float32(0.0), jnp.sqrt(ang_vel_err_sq))

        # --- Branchless auto-reset ---
        reset_state = self.reset(k_reset)
        merged_data = data.where(done_bool, reset_state.data)

        def select(r_val, c_val):
            return jnp.where(done_bool, r_val, c_val)

        def safe_s(val: jax.Array, default: float = 0.0) -> jax.Array:
            return jnp.where(is_unstable, jnp.float32(default), val.astype(jnp.float32))

        def safe_v(val: jax.Array) -> jax.Array:
            return jnp.where(is_unstable, jnp.zeros_like(val, dtype=jnp.float32), val.astype(jnp.float32))

        euler = quat_to_euler_xyz(data.qpos[3:7])
        rad2deg = jnp.float32(180.0 / jnp.pi)
        torque_abs = jnp.abs(data.actuator_force)

        metrics = {
            "track_lin_vel": safe_s(r_track_lin),
            "track_ang_vel": safe_s(r_track_ang),
            "feet_air_time": safe_s(r_air_time_weighted),
            "foot_clearance": safe_s(r_foot_clearance_weighted),
            "trot_gait": safe_s(cfg.w_trot_gait * r_trot_gait),
            "pen_airborne": safe_s(cfg.w_airborne * r_airborne),
            "pen_base_height": safe_s(cfg.w_base_height * r_base_height),
            "pen_lin_vel_z": safe_s(cfg.w_lin_vel_z * r_lin_vel_z),
            "pen_ang_vel_xy": safe_s(cfg.w_ang_vel_xy * r_ang_vel_xy),
            "pen_orientation": safe_s(cfg.w_orientation * r_orientation),
            "pen_torques": safe_s(cfg.w_torques * r_torques),
            "pen_action_rate": safe_s(cfg.w_action_rate * r_action_rate),
            "pen_action_smooth2": safe_s(cfg.w_action_smooth2 * r_action_smooth2),
            "pen_dof_acc": safe_s(cfg.w_dof_acc * r_dof_acc),
            "pen_dof_vel": safe_s(cfg.w_dof_vel * r_dof_vel),
            "pen_dof_pos_dev": safe_s(cfg.w_dof_pos_dev * r_dof_pos_dev),
            "pen_stand_still": safe_s(cfg.w_stand_still * r_stand_still),
            "pen_feet_slip": safe_s(cfg.w_feet_slip * r_feet_slip),
            "pen_long_air": safe_s(cfg.w_long_air * r_long_air),
            "pen_stuck": safe_s(cfg.w_stuck * r_stuck),
            "pen_hip_pos": safe_s(cfg.w_hip_pos * r_hip_pos),
            "pen_duty_sym": safe_s(cfg.w_duty_sym * r_duty_sym),
            "pen_lift_sym": safe_s(cfg.w_lift_sym * r_lift_sym),
            "reward_raw": reward_raw_safe,
            "lin_vel_err": lin_vel_err_safe,
            "ang_vel_err": ang_vel_err_safe,
            "pos_x": safe_s(data.qpos[0]),
            "pos_y": safe_s(data.qpos[1]),
            "base_z": safe_s(data.qpos[2], 0.53),
            "disp_xy": safe_s(jnp.linalg.norm(data.qpos[0:2])),
            "quat_w": safe_s(data.qpos[3], 1.0),
            "quat_x": safe_s(data.qpos[4]),
            "quat_y": safe_s(data.qpos[5]),
            "quat_z": safe_s(data.qpos[6]),
            "roll_deg": safe_s(euler[0] * rad2deg),
            "pitch_deg": safe_s(euler[1] * rad2deg),
            "yaw_deg": safe_s(euler[2] * rad2deg),
            "abs_roll_deg": safe_s(jnp.abs(euler[0]) * rad2deg),
            "abs_pitch_deg": safe_s(jnp.abs(euler[1]) * rad2deg),
            "gravity_bx": safe_s(g_b[0]),
            "gravity_by": safe_s(g_b[1]),
            "gravity_bz": safe_s(g_b[2], -1.0),
            "actual_vx": safe_s(lin_vel_b[0]),
            "actual_vy": safe_s(lin_vel_b[1]),
            "actual_vz": safe_s(lin_vel_b[2]),
            "actual_wx": safe_s(ang_vel_b[0]),
            "actual_wy": safe_s(ang_vel_b[1]),
            "actual_wz": safe_s(ang_vel_b[2]),
            "cmd_vx": state.command[0],
            "cmd_vy": state.command[1],
            "cmd_wz": state.command[2],
            "err_vx": safe_s(jnp.abs(lin_vel_b[0] - state.command[0])),
            "err_vy": safe_s(jnp.abs(lin_vel_b[1] - state.command[1])),
            "err_wz": safe_s(jnp.abs(ang_vel_b[2] - state.command[2])),
            "torque_max": safe_s(jnp.max(torque_abs)),
            "q_pos": safe_v(data.qpos[7:]),
            "q_off_abs": safe_v(jnp.abs(data.qpos[7:] - self.q_nom)),
            "q_dot_abs": safe_v(jnp.abs(data.qvel[6:])),
            "torque_abs": safe_v(torque_abs),
            "action_abs": jnp.abs(filtered_action).astype(jnp.float32),
            "foot_z": safe_v(foot_pos[:, 2]),
            "foot_contact": contact.astype(jnp.float32),
            "foot_slip": safe_v(per_foot_slip),
            "foot_air_time_leg": safe_v(air_rew_per_leg),
            "foot_clearance_leg": safe_v(clearance_per_leg),
        }

        return EnvState(
            data=merged_data,
            actor_obs=select(reset_state.actor_obs, next_actor_obs),
            critic_obs=select(reset_state.critic_obs, next_critic_obs),
            terminal_critic_obs=jnp.where(is_unstable, reset_state.critic_obs, next_critic_obs),
            reward=reward,
            done=done_bool.astype(jnp.float32),
            terminated=terminated_bool.astype(jnp.float32),
            truncated=truncated_bool.astype(jnp.float32),
            last_action=select(reset_state.last_action, filtered_action),
            proprio_history=select(reset_state.proprio_history, next_history),
            command=select(reset_state.command, next_cmd),
            feet_air_time=select(reset_state.feet_air_time, next_air_time),
            prev_contact=select(reset_state.prev_contact, contact),
            prev_foot_pos=select(reset_state.prev_foot_pos, foot_pos),
            duty_ema=select(reset_state.duty_ema, next_duty_ema),
            foot_z_ema=select(reset_state.foot_z_ema, next_foot_z_ema),
            step_count=select(reset_state.step_count, next_step),
            dr_friction=select(reset_state.dr_friction, state.dr_friction),
            dr_mass_scale=select(reset_state.dr_mass_scale, state.dr_mass_scale),
            dr_kp_scale=select(reset_state.dr_kp_scale, state.dr_kp_scale),
            next_push_step=select(reset_state.next_push_step, next_push_step),
            rng=rng,
            metrics=metrics,
        )
