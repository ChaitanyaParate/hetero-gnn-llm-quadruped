"""TensorBoard logging helper for Morpho-V2 RL training and MuJoCo evaluation."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np

JOINT_NAMES = (
    "LF_HAA",
    "LF_HFE",
    "LF_KFE",
    "RF_HAA",
    "RF_HFE",
    "RF_KFE",
    "LH_HAA",
    "LH_HFE",
    "LH_KFE",
    "RH_HAA",
    "RH_HFE",
    "RH_KFE",
)
FOOT_NAMES = ("LF", "RF", "LH", "RH")
ROLE_NAMES = ("HAA", "HFE", "KFE")


class TBLogger:
    """Thin TensorBoard wrapper with organized robotics debugging namespaces."""

    def __init__(self, log_dir: Optional[str], enabled: bool = True) -> None:
        self.log_dir = log_dir
        self._writer = None
        if not enabled or not log_dir:
            return
        try:
            from tensorboardX import SummaryWriter
        except ImportError:
            print(
                "[TBLogger] tensorboardX not installed; TensorBoard disabled. "
                "Install with: pip install tensorboard tensorboardX"
            )
            return
        os.makedirs(log_dir, exist_ok=True)
        self._writer = SummaryWriter(logdir=log_dir)
        print(f"[TBLogger] Writing TensorBoard events to: {log_dir}")

    @property
    def active(self) -> bool:
        return self._writer is not None

    def _add(self, tag: str, value: Any, step: int) -> None:
        if self._writer is None:
            return
        val = float(value)
        if np.isfinite(val):
            self._writer.add_scalar(tag, val, global_step=step)

    def log_training_metrics(self, step: int, metrics: Dict[str, Any]) -> None:
        """Log aggregated GPU rollout + PPO diagnostics to TensorBoard."""
        if self._writer is None:
            return

        # 01_reward
        for src_key, tb_name in (
            ("step_rew", "step_rew"),
            ("reward_raw", "reward_raw"),
            ("track_lin", "track_lin_vel"),
            ("track_ang_vel", "track_ang_vel"),
            ("air_time", "feet_air_time"),
            ("foot_clearance", "foot_clearance"),
            ("trot_gait", "trot_gait"),
            ("pen_airborne", "pen_airborne"),
            ("pen_base_height", "pen_base_height"),
            ("pen_lin_vel_z", "pen_lin_vel_z"),
            ("pen_ang_vel_xy", "pen_ang_vel_xy"),
            ("pen_orientation", "pen_orientation"),
            ("pen_torques", "pen_torques"),
            ("pen_action_rate", "pen_action_rate"),
            ("pen_action_smooth2", "pen_action_smooth2"),
            ("pen_dof_acc", "pen_dof_acc"),
            ("pen_dof_vel", "pen_dof_vel"),
            ("pen_dof_pos_dev", "pen_dof_pos_dev"),
            ("pen_stand_still", "pen_stand_still"),
            ("pen_feet_slip", "pen_feet_slip"),
            ("pen_long_air", "pen_long_air"),
            ("pen_stuck", "pen_stuck"),
            ("pen_stumble", "pen_stumble"),
            ("dir_align", "dir_align"),
            ("pen_ortho_drift", "pen_ortho_drift"),
            ("pen_pos_stuck", "pen_pos_stuck"),
            ("pen_hip_pos", "pen_hip_pos"),
            ("pen_duty_sym", "pen_duty_sym"),
            ("pen_lift_sym", "pen_lift_sym"),
        ):
            if src_key in metrics:
                self._add(f"01_reward/{tb_name}", metrics[src_key], step)

        # 02_base_pose (x, y, z, quaternion w/x/y/z, Euler roll/pitch/yaw, gravity)
        for src_key, tb_name in (
            ("pos_x", "pos_x"),
            ("pos_y", "pos_y"),
            ("base_z", "pos_z"),
            ("disp_xy", "disp_xy"),
            ("terrain_level", "terrain_level"),
            ("quat_w", "quat_w"),
            ("quat_x", "quat_x"),
            ("quat_y", "quat_y"),
            ("quat_z", "quat_z"),
            ("roll_deg", "roll_deg"),
            ("pitch_deg", "pitch_deg"),
            ("yaw_deg", "yaw_deg"),
            ("abs_roll_deg", "abs_roll_deg"),
            ("abs_pitch_deg", "abs_pitch_deg"),
            ("gravity_bx", "gravity_bx"),
            ("gravity_by", "gravity_by"),
            ("gravity_bz", "gravity_bz"),
        ):
            if src_key in metrics:
                self._add(f"02_base_pose/{tb_name}", metrics[src_key], step)

        # 03_velocity (linear & angular actual vs command & errors)
        for src_key, tb_name in (
            ("actual_vx", "actual_vx"),
            ("actual_vy", "actual_vy"),
            ("actual_vz", "actual_vz"),
            ("cmd_vx", "cmd_vx"),
            ("cmd_vy", "cmd_vy"),
            ("cmd_wz", "cmd_wz"),
            ("err_vx", "err_vx"),
            ("err_vy", "err_vy"),
            ("lin_err", "err_lin_xy"),
            ("actual_wx", "actual_wx"),
            ("actual_wy", "actual_wy"),
            ("actual_wz", "actual_wz"),
            ("ang_err", "err_wz"),
        ):
            if src_key in metrics:
                self._add(f"03_velocity/{tb_name}", metrics[src_key], step)

        # 04_joints_role & per-joint channels
        if "torque_max" in metrics:
            self._add("04_joints_role/torque_max", metrics["torque_max"], step)

        q_pos = np.asarray(metrics["q_pos"]) if "q_pos" in metrics else None
        q_off_abs = np.asarray(metrics["q_off_abs"]) if "q_off_abs" in metrics else None
        q_dot_abs = np.asarray(metrics["q_dot_abs"]) if "q_dot_abs" in metrics else None
        torque_abs = np.asarray(metrics["torque_abs"]) if "torque_abs" in metrics else None
        action_abs = np.asarray(metrics["action_abs"]) if "action_abs" in metrics else None

        for role_idx, role_name in enumerate(ROLE_NAMES):
            if q_off_abs is not None:
                self._add(f"04_joints_role/q_off_abs_{role_name}", np.mean(q_off_abs[role_idx::3]), step)
            if q_dot_abs is not None:
                self._add(f"04_joints_role/q_dot_abs_{role_name}", np.mean(q_dot_abs[role_idx::3]), step)
            if torque_abs is not None:
                self._add(f"04_joints_role/torque_abs_{role_name}", np.mean(torque_abs[role_idx::3]), step)
            if action_abs is not None:
                self._add(f"04_joints_role/action_abs_{role_name}", np.mean(action_abs[role_idx::3]), step)

        for j_idx, j_name in enumerate(JOINT_NAMES):
            if q_pos is not None:
                self._add(f"04b_joints_angle/{j_name}", q_pos[j_idx], step)
            if torque_abs is not None:
                self._add(f"04c_joints_torque/{j_name}", torque_abs[j_idx], step)
            if action_abs is not None:
                self._add(f"04d_joints_action/{j_name}", action_abs[j_idx], step)

        # 05_feet_gait
        if "air_time" in metrics:
            self._add("05_feet_gait/feet_air_time", metrics["air_time"], step)
        if "stumble_rate" in metrics:
            self._add("05_feet_gait/stumble_rate", metrics["stumble_rate"], step)
        foot_contact = np.asarray(metrics["foot_contact"]) if "foot_contact" in metrics else None
        foot_z = np.asarray(metrics["foot_z"]) if "foot_z" in metrics else None
        foot_slip = np.asarray(metrics["foot_slip"]) if "foot_slip" in metrics else None
        foot_air_leg = np.asarray(metrics["foot_air_time_leg"]) if "foot_air_time_leg" in metrics else None
        foot_clr_leg = np.asarray(metrics["foot_clearance_leg"]) if "foot_clearance_leg" in metrics else None
        for f_idx, f_name in enumerate(FOOT_NAMES):
            if foot_contact is not None:
                self._add(f"05_feet_gait/contact_duty_{f_name}", foot_contact[f_idx], step)
            if foot_z is not None:
                self._add(f"05_feet_gait/foot_z_{f_name}", foot_z[f_idx], step)
            if foot_slip is not None:
                self._add(f"05_feet_gait/foot_slip_{f_name}", foot_slip[f_idx], step)
            if foot_air_leg is not None:
                self._add(f"05_feet_gait/air_time_{f_name}", foot_air_leg[f_idx], step)
            if foot_clr_leg is not None:
                self._add(f"05_feet_gait/clearance_{f_name}", foot_clr_leg[f_idx], step)

        # 06_ppo
        for src_key, tb_name in (
            ("pg_loss", "pg_loss"),
            ("v_loss", "v_loss"),
            ("entropy", "entropy"),
            ("kl", "approx_kl"),
            ("clip_frac", "clip_frac"),
            ("sps", "sps"),
            ("term_per_1k", "term_per_1k"),
            ("crash_per_1k", "crash_per_1k"),
            ("fall_per_1k", "fall_per_1k"),
            ("trunc_per_1k", "trunc_per_1k"),
            ("std", "std_mean"),
        ):
            if src_key in metrics:
                self._add(f"06_ppo/{tb_name}", metrics[src_key], step)

        if "std_by_role" in metrics:
            std_roles = np.asarray(metrics["std_by_role"])
            for role_idx, role_name in enumerate(ROLE_NAMES):
                self._add(f"06_ppo/std_{role_name}", std_roles[role_idx], step)

    def log_eval_step(self, step_idx: int, data_dict: Dict[str, Any]) -> None:
        """Log 50 Hz single-robot evaluation curves (pose, velocity, joints, feet)."""
        if self._writer is None:
            return

        for key in (
            "pos_x",
            "pos_y",
            "pos_z",
            "quat_w",
            "quat_x",
            "quat_y",
            "quat_z",
            "roll_deg",
            "pitch_deg",
            "yaw_deg",
        ):
            if key in data_dict:
                self._add(f"01_eval_pose/{key}", data_dict[key], step_idx)

        for key in (
            "vx",
            "vy",
            "vz",
            "wx",
            "wy",
            "wz",
            "cmd_vx",
            "cmd_vy",
            "cmd_wz",
        ):
            if key in data_dict:
                self._add(f"02_eval_velocity/{key}", data_dict[key], step_idx)

        q_pos = data_dict.get("q_pos")
        torques = data_dict.get("torques")
        actions = data_dict.get("actions")
        for j_idx, j_name in enumerate(JOINT_NAMES):
            if q_pos is not None:
                self._add(f"03_eval_joints_angle/{j_name}", q_pos[j_idx], step_idx)
            if torques is not None:
                self._add(f"04_eval_joints_torque/{j_name}", torques[j_idx], step_idx)
            if actions is not None:
                self._add(f"05_eval_joints_action/{j_name}", actions[j_idx], step_idx)

        foot_z = data_dict.get("foot_z")
        if foot_z is not None:
            for f_idx, f_name in enumerate(FOOT_NAMES):
                self._add(f"06_eval_feet/foot_z_{f_name}", foot_z[f_idx], step_idx)

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
