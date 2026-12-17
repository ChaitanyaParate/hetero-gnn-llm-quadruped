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


@struct.dataclass
class EnvConfig:
    """Hyperparameters and reward weights for flat-ground ANYmal-C Pure-RL."""

    xml_path: str = "morpho_v2/assets/anybotics_anymal_c/scene_v2.xml"
    decimation: int = 10  # 500 Hz physics / 10 = 50 Hz policy
    episode_length: int = 1000  # 20.0 s at 50 Hz
    action_scale: float = 0.5  # ctrl = q_nom + action_scale * action
    history_len: int = 3
    cmd_resample_steps: int = 250  # Resample target command every 5.0 s
    stand_prob: float = 0.15  # Probability of zero-velocity stand command

    # Velocity command ranges (m/s, m/s, rad/s)
    lin_vel_x: Tuple[float, float] = (-0.6, 1.2)
    lin_vel_y: Tuple[float, float] = (-0.5, 0.5)
    ang_vel_z: Tuple[float, float] = (-1.0, 1.0)

    # Foot geometry & termination thresholds
    foot_contact_z_thresh: float = 0.038  # 0.03 m foot sphere radius + 0.008 m tol
    target_base_height: float = 0.52
    min_base_height: float = 0.30
    max_tilt_gz: float = -0.5  # cos(60 deg) = 0.5 -> g_b[2] > -0.5 means >60 deg tilt

    # Observation noise (0.0 for Day 2 baseline; increased on Day 4 for DR)
    obs_noise_scale: float = 0.0

    # Reward weights (Rudin-style positive tracking + smoothness)
    only_positive_rewards: bool = True
    w_track_lin_vel: float = 1.5
    w_track_ang_vel: float = 0.8
    w_feet_air_time: float = 2.0
    w_foot_clearance: float = 0.5
    w_base_height: float = -2.0
    w_lin_vel_z: float = -2.0
    w_ang_vel_xy: float = -0.05
    w_orientation: float = -2.0
    w_torques: float = -2.0e-5
    w_action_rate: float = -0.02
    w_dof_pos_dev: float = -0.05
    w_stand_still: float = -0.5
    w_feet_slip: float = -0.1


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
    step_count: jax.Array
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

    def _sample_command(self, rng: jax.Array) -> jax.Array:
        rng, k_vx, k_vy, k_wz, k_stand = jax.random.split(rng, 5)
        vx = jax.random.uniform(
            k_vx, (), minval=self.cfg.lin_vel_x[0], maxval=self.cfg.lin_vel_x[1]
        )
        vy = jax.random.uniform(
            k_vy, (), minval=self.cfg.lin_vel_y[0], maxval=self.cfg.lin_vel_y[1]
        )
        wz = jax.random.uniform(
            k_wz, (), minval=self.cfg.ang_vel_z[0], maxval=self.cfg.ang_vel_z[1]
        )
        cmd = jnp.array([vx, vy, wz], dtype=jnp.float32)

        is_stand = jax.random.uniform(k_stand, ()) < self.cfg.stand_prob
        is_tiny = (jnp.linalg.norm(cmd[:2]) < 0.1) & (jnp.abs(cmd[2]) < 0.1)
        return jnp.where(is_stand | is_tiny, jnp.zeros(3, dtype=jnp.float32), cmd)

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
        rng, k_yaw, k_q, k_cmd, k_obs = jax.random.split(rng, 5)

        yaw = jax.random.uniform(k_yaw, (), minval=-jnp.pi, maxval=jnp.pi)
        q_pert = jax.random.uniform(k_q, (12,), minval=-0.05, maxval=0.05)

        qpos = self.qpos0.at[3:7].set(yaw_to_quat(yaw))
        qpos = qpos.at[7:].set(self.q_nom + q_pert)
        qvel = jnp.zeros(self.mj_model.nv, dtype=jnp.float32)
        ctrl = self.q_nom

        data = self._mjx_data_template.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        data = mjx.forward(self.mjx_model, data)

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
        metrics = {
            "track_lin_vel": zero_f,
            "track_ang_vel": zero_f,
            "feet_air_time": zero_f,
            "base_z": data.qpos[2],
            "lin_vel_err": zero_f,
            "ang_vel_err": zero_f,
            "reward_raw": zero_f,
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
            step_count=jnp.int32(0),
            rng=rng,
            metrics=metrics,
        )

    def step(self, state: EnvState, action: jax.Array) -> EnvState:
        """Advance one 50 Hz policy step (10 x 500 Hz MJX physics substeps)."""
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = self.q_nom + self.cfg.action_scale * action
        data = state.data.replace(ctrl=ctrl)

        data = jax.lax.fori_loop(
            0,
            self.cfg.decimation,
            lambda _, d: mjx.step(self.mjx_model, d),
            data,
        )

        rng, k_obs, k_cmd, k_reset = jax.random.split(state.rng, 4)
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
            data, action, state.proprio_history, state.command, k_obs
        )

        # --- Reward terms (Rudin et al. style) ---
        lin_vel_err_sq = jnp.sum(jnp.square(lin_vel_b[:2] - state.command[:2]))
        ang_vel_err_sq = jnp.square(ang_vel_b[2] - state.command[2])

        r_track_lin = jnp.exp(-lin_vel_err_sq / 0.25)
        r_track_ang = jnp.exp(-ang_vel_err_sq / 0.25)

        # Debounced foot contact & air-time reward (encourages crisp trotting when moving)
        contact_filt = contact | state.prev_contact
        first_contact = (state.feet_air_time > 0.0) & contact_filt
        air_time = state.feet_air_time + self.control_dt
        moving = (jnp.linalg.norm(state.command[:2]) + jnp.abs(state.command[2])) > 0.1
        # Clamp contribution per touchdown so kangaroo hopping isn't over-rewarded
        air_term = jnp.clip(air_time - 0.20, -0.20, 0.30)
        r_air_time = jnp.sum(air_term * first_contact.astype(jnp.float32)) * moving.astype(
            jnp.float32
        )
        next_air_time = jnp.where(contact_filt, 0.0, air_time)

        # Swing foot ground clearance (encourages active leg lift while moving)
        swing_mask = (~contact_filt).astype(jnp.float32)
        foot_clearance = jnp.clip(foot_pos[:, 2] - 0.03, 0.0, 0.10)
        r_foot_clearance = jnp.sum(foot_clearance * swing_mask) * moving.astype(
            jnp.float32
        )

        # Stability & smoothness penalties
        r_base_height = jnp.square(data.qpos[2] - self.cfg.target_base_height)
        r_lin_vel_z = jnp.square(lin_vel_b[2])
        r_ang_vel_xy = jnp.sum(jnp.square(ang_vel_b[:2]))
        r_orientation = jnp.sum(jnp.square(g_b[:2]))
        r_torques = jnp.sum(jnp.square(data.actuator_force))
        r_action_rate = jnp.sum(jnp.square(action - state.last_action))
        r_dof_pos_dev = jnp.sum(jnp.square(data.qpos[7:] - self.q_nom))

        # Penalize joint motion when commanded to stand still
        is_stand_cmd = ~moving
        r_stand_still = jnp.sum(jnp.abs(data.qpos[7:] - self.q_nom)) * is_stand_cmd.astype(
            jnp.float32
        )

        # Penalize horizontal foot slip while in ground contact
        foot_vel_xy = (foot_pos[:, :2] - state.prev_foot_pos[:, :2]) / self.control_dt
        r_feet_slip = jnp.sum(
            jnp.sum(jnp.square(foot_vel_xy), axis=-1) * contact_filt.astype(jnp.float32)
        )

        cfg = self.cfg
        reward_raw = (
            cfg.w_track_lin_vel * r_track_lin
            + cfg.w_track_ang_vel * r_track_ang
            + cfg.w_feet_air_time * r_air_time
            + cfg.w_foot_clearance * r_foot_clearance
            + cfg.w_base_height * r_base_height
            + cfg.w_lin_vel_z * r_lin_vel_z
            + cfg.w_ang_vel_xy * r_ang_vel_xy
            + cfg.w_orientation * r_orientation
            + cfg.w_torques * r_torques
            + cfg.w_action_rate * r_action_rate
            + cfg.w_dof_pos_dev * r_dof_pos_dev
            + cfg.w_stand_still * r_stand_still
            + cfg.w_feet_slip * r_feet_slip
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

        metrics = {
            "track_lin_vel": jnp.where(is_unstable, jnp.float32(0.0), r_track_lin),
            "track_ang_vel": jnp.where(is_unstable, jnp.float32(0.0), r_track_ang),
            "feet_air_time": jnp.where(is_unstable, jnp.float32(0.0), r_air_time),
            "base_z": jnp.where(is_unstable, jnp.float32(0.53), data.qpos[2]),
            "lin_vel_err": lin_vel_err_safe,
            "ang_vel_err": ang_vel_err_safe,
            "reward_raw": reward_raw_safe,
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
            last_action=select(reset_state.last_action, action),
            proprio_history=select(reset_state.proprio_history, next_history),
            command=select(reset_state.command, next_cmd),
            feet_air_time=select(reset_state.feet_air_time, next_air_time),
            prev_contact=select(reset_state.prev_contact, contact),
            prev_foot_pos=select(reset_state.prev_foot_pos, foot_pos),
            step_count=select(reset_state.step_count, next_step),
            rng=rng,
            metrics=metrics,
        )
