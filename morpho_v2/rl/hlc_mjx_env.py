"""Stage 2 closed-loop MJX environment for the Goal-Free, FiLM Intent-Conditioned HLC.

Wraps the full ANYmal-C MuJoCo MJX physics engine (`demo_apartment.xml`) with the
frozen `stair_recovery_gnn` HeteroGNN low-level policy running 5 x 50 Hz steps per
10 Hz HLC decision. Reuses the exact sensor, intent, affordance, collision-footprint,
and reward functions from `hlc_env.py` so Stage 1 -> Stage 2 -> ONNX -> ROS 2 C++
share a single bit-identical observation/action contract.
"""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
from flax import struct

from .env_anymal import (
    AnymalEnv,
    EnvConfig,
    EnvState,
    quat_rotate_inv,
    quat_to_euler_xyz,
)
from .hlc_env import (
    CLS_OBSTACLE,
    CLS_STAIR,
    HLC_DT,
    MODE_CLIMB_STAIRS,
    MODE_EXPLORE,
    MODE_MOVE_DIR,
    MODE_STOP,
    MODE_TURN,
    NOVELTY_NX,
    NOVELTY_NY,
    WORLD_NX,
    WORLD_NY,
    WORLD_RES,
    WORLD_X_MIN,
    WORLD_Y_MIN,
    HlcEnvConfig,
    HlcObs,
    HlcSurrogateEnv,
    build_hlc_map_bank,
    compute_hlc_mode_reward,
    compute_hlc_narrow_reward,
    map_hlc_action,
)
from .networks import AsymmetricHeteroGNNActorCritic
from .ppo import load_checkpoint
from .robot_graph import StaticGraphSpec


@struct.dataclass
class HlcMjxEnvConfig(HlcEnvConfig):
    """Configuration for Stage 2 closed-loop HLC fine-tuning over frozen LLC."""

    demo_xml: str = "morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml"
    llc_checkpoint: str = "morpho_v2/checkpoints/stair_recovery_gnn/best.pkl"
    episode_length: int = 600  # 60 s (1 min) @ 10 Hz
    llc_substeps: int = 5      # 5 x 50 Hz = 10 Hz HLC
    enable_dr: bool = True
    obs_noise_scale: float = 1.0
    lidar_noise_scale: float = 1.0
    long_stair_spawn_prob: float = 0.25
    stair_spawn_prob: float = 0.25
    apartment_prob: float = 1.0


@struct.dataclass
class HlcMjxEnvState:
    """Vectorizable Stage 2 closed-loop MJX HLC state."""

    obs: HlcObs
    affordance_target: jax.Array  # (8,) float32
    reward: jax.Array
    done: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    ll_state: EnvState
    prev_cmd: jax.Array
    intent: jax.Array
    next_intent_step: jax.Array
    visited: jax.Array  # (NOVELTY_NX, NOVELTY_NY) bool
    step_count: jax.Array
    rng: jax.Array
    metrics: Dict[str, jax.Array]


class HlcMjxEnv:
    """Closed-loop 10 Hz HLC env executing a frozen 50 Hz HeteroGNN LLC in MJX."""

    def __init__(self, cfg: HlcMjxEnvConfig | None = None):
        self.cfg = cfg if cfg is not None else HlcMjxEnvConfig()

        # 1. Load frozen low-level HeteroGNN policy
        ckpt = load_checkpoint(self.cfg.llc_checkpoint)
        ll_env_cfg = ckpt["env_cfg"]
        ll_model_cfg = ckpt["model_cfg"]
        if ll_model_cfg.get("arch") != "asymmetric_heterognn":
            raise ValueError(
                f"Expected asymmetric_heterognn LLC checkpoint, got {ll_model_cfg.get('arch')}"
            )
        graph = StaticGraphSpec.from_dict(ll_model_cfg["graph"])
        self.ll_model = AsymmetricHeteroGNNActorCritic(
            graph=graph,
            history_len=int(ll_model_cfg["history_len"]),
            d_model=int(ll_model_cfg["d_model"]),
            num_heads=int(ll_model_cfg["num_heads"]),
            num_layers=int(ll_model_cfg["num_layers"]),
            terrain_dim=int(ll_model_cfg.get("terrain_dim", 0)),
            critic_hidden=tuple(ll_model_cfg["critic_hidden"]),
        )
        self.ll_params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
        self.ll_rms_mean = jnp.asarray(ckpt["actor_rms"]["mean"], dtype=jnp.float32)
        self.ll_rms_std = jnp.sqrt(
            jnp.maximum(jnp.asarray(ckpt["actor_rms"]["var"], dtype=jnp.float32), 1.0e-4)
        )
        self.ll_action_clip = float(ll_env_cfg.get("action_clip", 2.5))

        # 2. Construct MJX physics environment (no internal resets/resamples mid-HLC episode)
        self.ll_env = AnymalEnv(
            EnvConfig(
                xml_path=self.cfg.demo_xml,
                enable_terrain=True,
                enable_dr=self.cfg.enable_dr,
                enable_pushes=False,
                enable_leg_trips=False,
                enable_trip_spawns=False,
                enable_heading_cmd=False,
                terminate_on_crash=True,
                episode_length=999_999,
                cmd_resample_steps=999_999,
                obs_noise_scale=self.cfg.obs_noise_scale,
                lidar_noise_scale=self.cfg.lidar_noise_scale,
                long_stair_spawn_prob=self.cfg.long_stair_spawn_prob,
                stair_spawn_prob=self.cfg.stair_spawn_prob,
            )
        )
        self._cmd_start = self.ll_env._cmd_start
        self._cmd_end = self.ll_env._cmd_end

        # 3. Single-map rasterized demo_apartment.xml reused for exact Stage 1 sensors & rewards
        map_bank = build_hlc_map_bank(num_maps=1, demo_xml=self.cfg.demo_xml, seed=0)
        self._sensor_helper = HlcSurrogateEnv(map_bank, self.cfg)
        self.maps = map_bank

    @staticmethod
    def _extract_pose_vel(data) -> Tuple[jax.Array, ...]:
        q = data.qpos[3:7]
        x = data.qpos[0].astype(jnp.float32)
        y = data.qpos[1].astype(jnp.float32)
        z_ground = (data.qpos[2] - 0.53).astype(jnp.float32)
        yaw = quat_to_euler_xyz(q)[2].astype(jnp.float32)
        lin_vel_b = quat_rotate_inv(q, data.qvel[0:3])
        vx_b = lin_vel_b[0].astype(jnp.float32)
        vy_b = lin_vel_b[1].astype(jnp.float32)
        vw_b = data.qvel[5].astype(jnp.float32)
        return x, y, z_ground, yaw, vx_b, vy_b, vw_b

    def reset(self, rng: jax.Array) -> HlcMjxEnvState:
        rng, k_ll, k_int, k_idt, k_sen = jax.random.split(rng, 5)
        ll_state = self.ll_env.reset(k_ll)
        zero_cmd = jnp.zeros(3, dtype=jnp.float32)
        ll_obs = ll_state.actor_obs.at[self._cmd_start : self._cmd_end].set(zero_cmd)
        ll_state = ll_state.replace(
            command=zero_cmd,
            actor_obs=ll_obs,
            use_heading_lock=jnp.bool_(False),
        )

        x, y, z, yaw, vx, vy, vw = self._extract_pose_vel(ll_state.data)
        intent = self._sensor_helper._sample_intent(k_int)
        next_intent_step = jax.random.randint(
            k_idt,
            (),
            minval=self.cfg.intent_interval_min,
            maxval=self.cfg.intent_interval_max + 1,
        )

        visited = jnp.zeros((NOVELTY_NX, NOVELTY_NY), dtype=jnp.bool_)
        vix, viy = self._sensor_helper._visit_idx(x, y)
        visited = visited.at[vix, viy].set(True)

        obs, aff_target, _ = self._sensor_helper._compute_sensors(
            jnp.int32(0), x, y, z, yaw, vx, vy, vw, zero_cmd, intent, k_sen
        )
        zero_f = jnp.float32(0.0)
        metrics = {
            "reward": zero_f,
            "rew_alive": zero_f,
            "rew_mode": zero_f,
            "rew_narrow": zero_f,
            "rew_hall_center": zero_f,
            "rew_margin": zero_f,
            "rew_smooth": zero_f,
            "rew_sign_flip": zero_f,
            "rew_term": zero_f,
            "mode_stop_mask": zero_f,
            "mode_move_mask": zero_f,
            "mode_turn_mask": zero_f,
            "mode_climb_mask": zero_f,
            "mode_explore_mask": zero_f,
            "mode_stop_val": zero_f,
            "mode_move_val": zero_f,
            "mode_turn_val": zero_f,
            "mode_climb_val": zero_f,
            "mode_explore_val": zero_f,
            "collided": zero_f,
            "fell": zero_f,
            "terminated": zero_f,
            "done": zero_f,
            "ep_len_done": zero_f,
            "cmd_vx": zero_f,
            "cmd_vy_abs": zero_f,
            "cmd_vw_abs": zero_f,
            "new_cell": zero_f,
            "obs_dist": jnp.float32(1.0),
            "in_narrow": zero_f,
            "in_hallway": zero_f,
            "on_stair": obs.priv_state[4],
        }
        return HlcMjxEnvState(
            obs=obs,
            affordance_target=aff_target,
            reward=zero_f,
            done=zero_f,
            terminated=zero_f,
            truncated=zero_f,
            ll_state=ll_state,
            prev_cmd=zero_cmd,
            intent=intent,
            next_intent_step=next_intent_step,
            visited=visited,
            step_count=jnp.int32(0),
            rng=rng,
            metrics=metrics,
        )

    def step(self, state: HlcMjxEnvState, raw_action: jax.Array) -> HlcMjxEnvState:
        rng, k_int, k_idt, k_sen, k_rst = jax.random.split(state.rng, 5)
        cmd = map_hlc_action(raw_action)

        x_prev, y_prev, z_prev, yaw_prev, vx_prev, vy_prev, vw_prev = self._extract_pose_vel(
            state.ll_state.data
        )
        map_id = jnp.int32(0)
        wz_map = self.maps.world_z[map_id]
        wc_map = self.maps.world_cls[map_id]
        obs_dist_map = self.maps.world_obs_dist[map_id]
        stair_dist_map = self.maps.world_stair_dist[map_id]
        stair_dir_map = self.maps.world_stair_dir[map_id]
        ix_prev, iy_prev = self._sensor_helper._world_to_idx(x_prev, y_prev)

        # 1. Step frozen 50 Hz HeteroGNN LLC for `llc_substeps` (default 5 -> 10 Hz HLC)
        deg2rad = jnp.float32(jnp.pi / 180.0)
        init_carry = (
            state.ll_state,
            jnp.bool_(False),  # any_term
            jnp.bool_(False),  # any_crash
            jnp.bool_(False),  # any_fell
            x_prev,
            y_prev,
            z_prev,
            yaw_prev,
            vx_prev,
            vy_prev,
            vw_prev,
        )

        def substep_fn(carry, _):
            sub_st, any_term, any_crash, any_fell, px, py, pz, pyaw, pvx, pvy, pvw = carry
            sub_obs = sub_st.actor_obs.at[self._cmd_start : self._cmd_end].set(cmd)
            sub_st = sub_st.replace(
                command=cmd,
                actor_obs=sub_obs,
                use_heading_lock=jnp.bool_(False),
            )
            obs_norm = (sub_obs - self.ll_rms_mean) / self.ll_rms_std
            ll_mean, _ = jax.lax.stop_gradient(
                self.ll_model.apply(self.ll_params, obs_norm, method=self.ll_model.act)
            )
            ll_act = jnp.clip(ll_mean, -self.ll_action_clip, self.ll_action_clip)
            sub_next = self.ll_env.step(sub_st, ll_act)

            step_term = sub_next.terminated > 0.5
            step_crash = sub_next.metrics["crashed"] > 0.5
            step_fell = sub_next.metrics["fell"] > 0.5

            # Preserve the last pre-reset pose/vel if AnymalEnv auto-reset on termination
            keep = ~any_term
            m_x = sub_next.metrics["pos_x"].astype(jnp.float32)
            m_y = sub_next.metrics["pos_y"].astype(jnp.float32)
            m_z = jnp.where(
                step_term,
                pz,
                (sub_next.data.qpos[2] - 0.53).astype(jnp.float32),
            )
            m_yaw = sub_next.metrics["yaw_deg"].astype(jnp.float32) * deg2rad
            m_vx = sub_next.metrics["actual_vx"].astype(jnp.float32)
            m_vy = sub_next.metrics["actual_vy"].astype(jnp.float32)
            m_vw = sub_next.metrics["actual_wz"].astype(jnp.float32)

            nx = jnp.where(keep, m_x, px)
            ny = jnp.where(keep, m_y, py)
            nz = jnp.where(keep, m_z, pz)
            nyaw = jnp.where(keep, m_yaw, pyaw)
            nvx = jnp.where(keep, m_vx, pvx)
            nvy = jnp.where(keep, m_vy, pvy)
            nvw = jnp.where(keep, m_vw, pvw)

            return (
                sub_next,
                any_term | step_term,
                any_crash | step_crash,
                any_fell | step_fell,
                nx,
                ny,
                nz,
                nyaw,
                nvx,
                nvy,
                nvw,
            ), None

        (
            ll_next,
            any_term,
            any_crash,
            any_fell,
            x_new,
            y_new,
            z_raw,
            yaw_new,
            vx_new,
            vy_new,
            vw_new,
        ), _ = jax.lax.scan(substep_fn, init_carry, None, length=self.cfg.llc_substeps)

        x_new = jnp.clip(
            x_new,
            self.maps.world_x_min + 0.1,
            self.maps.world_x_min + self.maps.world_nx * WORLD_RES - 0.1,
        )
        y_new = jnp.clip(
            y_new,
            self.maps.world_y_min + 0.1,
            self.maps.world_y_min + self.maps.world_ny * WORLD_RES - 0.1,
        )
        c_y = jnp.cos(yaw_new)
        s_y = jnp.sin(yaw_new)

        # 2. Check both real MJX crash/fall AND 2.5D footprint obstacle collision
        sh = self._sensor_helper
        fp_wx = x_new + c_y * sh._fp_lx - s_y * sh._fp_ly
        fp_wy = y_new + s_y * sh._fp_lx + c_y * sh._fp_ly
        fp_ix, fp_iy = sh._world_to_idx(fp_wx, fp_wy)
        ix_c, iy_c = sh._world_to_idx(x_new, y_new)

        obs_dist = obs_dist_map[ix_c, iy_c]
        fp_collided = jnp.any(wc_map[fp_ix, fp_iy] == CLS_OBSTACLE) | (obs_dist < 0.24)
        collided = any_crash | fp_collided
        fell = any_fell & (~collided)
        terminated_bool = any_term | fp_collided

        z_map = wz_map[ix_c, iy_c]
        z_new = jnp.where(terminated_bool, z_prev, z_map)
        on_stair = wc_map[ix_c, iy_c] == CLS_STAIR

        # 3. Novelty tracking for EXPLORE mode
        vix, viy = sh._visit_idx(x_new, y_new)
        is_new_cell = (~state.visited[vix, viy]) & (~terminated_bool)
        visited_new = state.visited.at[vix, viy].set(True)

        # 4. Intent schedule & sensors for the next HLC step
        next_step = state.step_count + 1
        do_resample = next_step >= state.next_intent_step
        new_intent = sh._sample_intent(k_int)
        next_intent = jnp.where(do_resample, new_intent, state.intent)
        next_int_step = jnp.where(
            do_resample,
            next_step
            + jax.random.randint(
                k_idt,
                (),
                minval=self.cfg.intent_interval_min,
                maxval=self.cfg.intent_interval_max + 1,
            ),
            state.next_intent_step,
        )

        next_obs, aff_target, clean_ranges = sh._compute_sensors(
            map_id,
            x_new,
            y_new,
            z_map,
            yaw_new,
            vx_new,
            vy_new,
            vw_new,
            cmd,
            next_intent,
            k_sen,
        )

        # 5. Exact shared zero-goal mode-conditioned reward + real fall/crash penalty
        obs_d_prev = obs_dist_map[ix_prev, iy_prev]
        st_d_prev = stair_dist_map[ix_prev, iy_prev]
        st_d_new = stair_dist_map[ix_c, iy_c]
        st_dir_w = stair_dir_map[ix_c, iy_c]
        st_bx = c_y * st_dir_w[0] + s_y * st_dir_w[1]
        st_by = -s_y * st_dir_w[0] + c_y * st_dir_w[1]
        r_mode, mode_info = compute_hlc_mode_reward(
            intent=state.intent,
            cmd=cmd,
            vx_new=vx_new,
            vy_new=vy_new,
            vw_new=vw_new,
            z_prev=z_prev,
            z_new=z_new,
            obs_dist_prev=obs_d_prev,
            obs_dist_new=obs_dist,
            st_d_prev=st_d_prev,
            st_d_new=st_d_new,
            st_bx=st_bx,
            st_by=st_by,
            on_stair=on_stair,
            is_new_cell=is_new_cell,
            clean_ranges=clean_ranges,
            idx_f=sh._idx_f,
            stair_f=aff_target[4],
        )

        r_narrow, in_narrow_f = compute_hlc_narrow_reward(
            state.intent,
            vx_new,
            vy_new,
            obs_dist,
            clean_ranges,
            terminated_bool,
            self.cfg.w_narrow_space,
        )
        near_obs = (obs_dist < self.cfg.obs_margin_thresh).astype(jnp.float32)
        r_margin = self.cfg.w_obs_margin * jnp.exp(-obs_dist / 0.10) * near_obs
        dcmd = cmd - state.prev_cmd
        r_smooth = self.cfg.w_smooth * (dcmd[0] * dcmd[0] + 1.8 * dcmd[1] * dcmd[1] + 1.8 * dcmd[2] * dcmd[2])
        vy_flip = ((cmd[1] * state.prev_cmd[1]) < -1.0e-4).astype(jnp.float32) * (
            jnp.minimum(jnp.abs(cmd[1]), jnp.abs(state.prev_cmd[1])) / 0.40
        )
        vw_flip = ((cmd[2] * state.prev_cmd[2]) < -1.0e-4).astype(jnp.float32) * (
            jnp.minimum(jnp.abs(cmd[2]), jnp.abs(state.prev_cmd[2])) / 0.90
        )
        r_sign_flip = self.cfg.w_sign_flip * (vy_flip + vw_flip)
        r_term = jnp.where(
            terminated_bool,
            jnp.float32(self.cfg.w_termination),
            jnp.float32(0.0),
        )
        reward = (self.cfg.w_alive + r_mode + r_narrow + r_margin + r_smooth + r_sign_flip) * HLC_DT + r_term

        truncated_bool = (next_step >= self.cfg.episode_length) & (~terminated_bool)
        done_bool = terminated_bool | truncated_bool

        # 6. Branchless auto-reset
        rst = self.reset(k_rst)

        def sel(r_v, c_v):
            return jnp.where(done_bool, r_v, c_v)

        merged_data = ll_next.data.where(done_bool, rst.ll_state.data)
        merged_ll_state = jax.tree_util.tree_map(sel, rst.ll_state, ll_next).replace(
            data=merged_data
        )
        next_obs_merged = jax.tree_util.tree_map(sel, rst.obs, next_obs)

        active_mode = mode_info["mode"]
        m_stop = (active_mode == MODE_STOP).astype(jnp.float32)
        m_move = (active_mode == MODE_MOVE_DIR).astype(jnp.float32)
        m_turn = (active_mode == MODE_TURN).astype(jnp.float32)
        m_climb = (active_mode == MODE_CLIMB_STAIRS).astype(jnp.float32)
        m_explore = (active_mode == MODE_EXPLORE).astype(jnp.float32)
        metrics = {
            "reward": reward.astype(jnp.float32),
            "rew_alive": jnp.float32(self.cfg.w_alive * HLC_DT),
            "rew_mode": (r_mode * HLC_DT).astype(jnp.float32),
            "rew_narrow": (r_narrow * HLC_DT).astype(jnp.float32),
            "rew_hall_center": (mode_info["r_hall_center"] * HLC_DT).astype(jnp.float32),
            "rew_margin": (r_margin * HLC_DT).astype(jnp.float32),
            "rew_smooth": (r_smooth * HLC_DT).astype(jnp.float32),
            "rew_sign_flip": (r_sign_flip * HLC_DT).astype(jnp.float32),
            "rew_term": r_term.astype(jnp.float32),
            "mode_stop_mask": m_stop,
            "mode_move_mask": m_move,
            "mode_turn_mask": m_turn,
            "mode_climb_mask": m_climb,
            "mode_explore_mask": m_explore,
            "mode_stop_val": (m_stop * mode_info["r_stop"]).astype(jnp.float32),
            "mode_move_val": (m_move * mode_info["r_move"]).astype(jnp.float32),
            "mode_turn_val": (m_turn * mode_info["r_turn"]).astype(jnp.float32),
            "mode_climb_val": (m_climb * mode_info["r_climb"]).astype(jnp.float32),
            "mode_explore_val": (m_explore * mode_info["r_explore"]).astype(jnp.float32),
            "collided": collided.astype(jnp.float32),
            "fell": fell.astype(jnp.float32),
            "terminated": terminated_bool.astype(jnp.float32),
            "done": done_bool.astype(jnp.float32),
            "ep_len_done": jnp.where(done_bool, next_step.astype(jnp.float32), jnp.float32(0.0)),
            "cmd_vx": cmd[0].astype(jnp.float32),
            "cmd_vy_abs": jnp.abs(cmd[1]).astype(jnp.float32),
            "cmd_vw_abs": jnp.abs(cmd[2]).astype(jnp.float32),
            "new_cell": is_new_cell.astype(jnp.float32),
            "obs_dist": obs_dist.astype(jnp.float32),
            "in_narrow": in_narrow_f.astype(jnp.float32),
            "in_hallway": mode_info["in_hallway"].astype(jnp.float32),
            "on_stair": on_stair.astype(jnp.float32),
        }

        return HlcMjxEnvState(
            obs=next_obs_merged,
            affordance_target=sel(rst.affordance_target, aff_target),
            reward=reward,
            done=done_bool.astype(jnp.float32),
            terminated=terminated_bool.astype(jnp.float32),
            truncated=truncated_bool.astype(jnp.float32),
            ll_state=merged_ll_state,
            prev_cmd=sel(rst.prev_cmd, cmd),
            intent=sel(rst.intent, next_intent),
            next_intent_step=sel(rst.next_intent_step, next_int_step),
            visited=sel(rst.visited, visited_new),
            step_count=sel(rst.step_count, next_step),
            rng=rng,
            metrics=metrics,
        )
