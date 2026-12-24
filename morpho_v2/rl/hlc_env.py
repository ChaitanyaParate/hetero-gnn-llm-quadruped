"""Stage 1 fast 2.5D JAX surrogate environment for the Goal-Free, FiLM Intent-Conditioned HLC.

Matches the exact deploy-time ROS 2 C++ observation/action contract:
  - ego_grid:    (33, 33, 3) float32 yaw-aligned local grid @ 0.15 m ([-2.40, +2.40] m)
                   Ch0: relative height (z - robot_z) / 1.5 clipped to [-1, 1]
                   Ch1: climbable Stair mask (0 or 1)
                   Ch2: Obstacle (1.0) / Unknown shadow (0.5) / Free (0.0)
  - polar_rays:  (36, 1) float32 normalized range [0, 1] (max 6.0 m, 0..350 deg CCW from +X)
  - proprio:     (6,) float32 [vx, vy, vw, prev_cmd_vx, prev_cmd_vy, prev_cmd_vw]
  - intent:      (9,) float32 [mode_onehot(5), des_dir_xy(2), des_turn(1), speed_scale(1)]
                   Modes: 0=STOP, 1=MOVE_DIR, 2=TURN, 3=CLIMB_STAIRS, 4=EXPLORE
  - action out:  (3,) cmd_vel [vx in [-0.45, 0.85], vy in [-0.40, 0.40], vw in [-0.90, 0.90]]
  - affordances: (8,) float32 [clear_F, clear_L, clear_R, clear_B, stair_F, stair_L, stair_R, blocked]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from scipy.ndimage import distance_transform_edt

from .terrain_arena import build_arena_from_mj_model

# --- Shared HLC Contract Constants (Stage 1, Stage 2, ONNX, ROS 2 C++) ---
HLC_DT = 0.10  # 10 Hz high-level control
WORLD_NX = 160
WORLD_NY = 108
WORLD_RES = 0.15
WORLD_X_MIN = -10.0  # [-10.0, 14.0] m (matches demo_apartment.xml)
WORLD_Y_MIN = -8.1   # [-8.1, +8.1] m

EGO_GRID_SIZE = 33
EGO_GRID_RES = 0.15
EGO_HALF_EXTENT = 0.5 * (EGO_GRID_SIZE - 1) * EGO_GRID_RES  # 2.40 m

NUM_POLAR_RAYS = 36
POLAR_MAX_RANGE = 6.0
POLAR_MARCH_STEPS = 40  # 40 * 0.15 m = 6.0 m

PROPRIO_DIM = 6
INTENT_DIM = 9
AFFORDANCE_DIM = 8
PRIV_DIM = 6

MODE_STOP = 0
MODE_MOVE_DIR = 1
MODE_TURN = 2
MODE_CLIMB_STAIRS = 3
MODE_EXPLORE = 4

NOVELTY_NX = 32
NOVELTY_NY = 24
NOVELTY_RES = 0.75

MAX_SPAWNS_PER_MAP = 1024
CLS_FLAT = 0
CLS_STAIR = 1
CLS_OBSTACLE = 2


def map_hlc_action(raw_action: jax.Array) -> jax.Array:
    """Map unconstrained network output to exact deployable (vx, vy, vw) envelope."""
    u = jnp.tanh(raw_action)
    vx = jnp.where(u[..., 0] >= 0.0, 0.85 * u[..., 0], 0.45 * u[..., 0])
    vy = 0.40 * u[..., 1]
    vw = 0.90 * u[..., 2]
    return jnp.stack([vx, vy, vw], axis=-1)


def compute_hlc_mode_reward(
    intent: jax.Array,
    cmd: jax.Array,
    vx_new: jax.Array,
    vy_new: jax.Array,
    vw_new: jax.Array,
    z_prev: jax.Array,
    z_new: jax.Array,
    obs_dist_prev: jax.Array,
    obs_dist_new: jax.Array,
    st_d_prev: jax.Array,
    st_d_new: jax.Array,
    st_bx: jax.Array,
    st_by: jax.Array,
    on_stair: jax.Array,
    is_new_cell: jax.Array,
    clean_ranges: jax.Array,
    idx_f: jax.Array,
    stair_f: jax.Array = jnp.float32(0.0),
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Shared zero-goal, mode-conditioned reward with open-space straightness regularizer."""
    mode = jnp.argmax(intent[:5])
    des_dx = intent[5]
    des_dy = intent[6]
    des_turn = intent[7]
    spd_scale = intent[8]
    v_xy_sq = vx_new * vx_new + vy_new * vy_new
    v_speed = jnp.sqrt(v_xy_sq + 1.0e-8)
    vw_sq = vw_new * vw_new

    # Mode 0: STOP (axis-normalized zero-creep penalty + dual-scale capture basin)
    cmd_norm = jnp.array([cmd[0] / 0.85, cmd[1] / 0.40, cmd[2] / 0.90], dtype=jnp.float32)
    r_stop = (
        1.5 * jnp.exp(-(v_xy_sq + 0.5 * vw_sq) / 0.12)
        + 2.0 * jnp.exp(-(v_xy_sq + 0.5 * vw_sq) / 0.015)
        - 2.5 * jnp.sum(jnp.square(cmd_norm))
        - 1.5 * jnp.sum(jnp.abs(cmd_norm))
    )

    # Mode 1: MOVE_DIR (quadruped forward-and-turn when clear; sidestep dodging when blocked)
    des_ang_signed = jnp.arctan2(des_dy, des_dx)
    des_ang = des_ang_signed % (2.0 * jnp.pi)
    des_r_idx = (
        jnp.round(des_ang / (2.0 * jnp.pi / NUM_POLAR_RAYS)).astype(jnp.int32) % NUM_POLAR_RAYS
    )
    des_clear = clean_ranges[des_r_idx]
    des_speed = jnp.maximum(0.70 * spd_scale, 0.25)
    align_cos = jnp.maximum(0.0, des_dx)
    des_vx = des_speed * align_cos
    des_vw = jnp.clip(1.6 * des_ang_signed, -0.85, 0.85)
    clear_no_crab = ((des_clear >= 0.65) & (obs_dist_new >= 0.40)).astype(jnp.float32)
    turn_only = (des_dx < 0.25).astype(jnp.float32)
    # Pure-LiDAR ROSpug narrow-hallway detection (scaled x2.2 for ANYmal-C)
    center_front = jnp.min(clean_ranges[jnp.array([35, 0, 1], dtype=jnp.int32)])
    lat_left = jnp.min(clean_ranges[jnp.array([7, 8, 9, 10, 11], dtype=jnp.int32)])
    lat_right = jnp.min(clean_ranges[jnp.array([25, 26, 27, 28, 29], dtype=jnp.int32)])
    in_hallway = (lat_left < 1.45) & (lat_right < 1.45) & (center_front > 1.30)
    center_score = jnp.clip(1.0 - jnp.abs(lat_left - lat_right) / 0.50, 0.0, 1.0)
    straight_score = jnp.exp(-jnp.square(vw_new / 0.25))
    fwd_score = jnp.clip(vx_new / 0.50, 0.0, 1.0)
    r_hall_center = 1.0 * in_hallway.astype(jnp.float32) * center_score * straight_score * fwd_score

    stair_entry = ((stair_f > 0.5) & (des_dx > 0.65) & (des_clear >= 0.65)).astype(jnp.float32)
    r_move_clear = (
        3.0 * align_cos * jnp.clip(vx_new / jnp.maximum(des_vx, 0.20), -0.5, 1.0)
        + 1.5 * stair_entry * jnp.clip(vx_new / des_speed, 0.0, 1.0)
        - 1.5 * stair_entry * vw_sq
        - 1.5 * turn_only * (vx_new * vx_new)
        + 1.8 * jnp.exp(-jnp.square(vw_new - des_vw) / 0.12)
        - 1.0 * jnp.square(vw_new - des_vw)
        - 3.5 * clear_no_crab * (vy_new * vy_new)
        - 2.0 * clear_no_crab * jnp.abs(vy_new)
        - 2.0 * clear_no_crab * jnp.abs(cmd[1] / 0.40)
        + jnp.where(des_dx > 0.5, r_hall_center, 0.0)
    )

    # Blocked ahead: steer/slide toward the more open front flank (learns symmetric left/right dodging!)
    left_bins = (des_r_idx + jnp.array([2, 3, 4, 5], dtype=jnp.int32)) % NUM_POLAR_RAYS
    right_bins = (des_r_idx + jnp.array([-2, -3, -4, -5], dtype=jnp.int32)) % NUM_POLAR_RAYS
    left_open = jnp.mean(clean_ranges[left_bins])
    right_open = jnp.mean(clean_ranges[right_bins])
    gap_diff = left_open - right_open
    open_sign = jnp.where(gap_diff > 0.15, 1.0, jnp.where(gap_diff < -0.15, -1.0, 0.0))
    has_open_side = jnp.abs(open_sign) > 0.5
    slide_dx = -des_dy * open_sign
    slide_dy = des_dx * open_sign
    v_slide = vx_new * slide_dx + vy_new * slide_dy
    r_evade_gap = (
        1.6 * jnp.clip(v_slide / 0.35, -0.5, 1.0)
        + 1.2 * jnp.clip((vw_new * open_sign) / 0.60, -0.5, 1.0)
        + 0.6 * jnp.clip((obs_dist_new - obs_dist_prev) / 0.06, -1.0, 1.0)
    )
    r_evade_sym = (
        1.0 * jnp.clip((obs_dist_new - obs_dist_prev) / 0.06, -1.0, 1.0)
        + 0.8 * jnp.clip(jnp.abs(vw_new) / 0.70, 0.0, 1.0)
    )
    r_move_blocked = jnp.where(has_open_side, r_evade_gap, r_evade_sym)
    r_move = jnp.where(des_clear >= 0.48, r_move_clear, r_move_blocked)

    # Mode 2: TURN (true in-place rotation, zero forward/lateral drift)
    des_wz = des_turn * 0.85 * spd_scale
    xy_cmd_norm = jnp.array([cmd[0] / 0.85, cmd[1] / 0.40], dtype=jnp.float32)
    r_turn = (
        1.5 * jnp.exp(-jnp.square(vw_new - des_wz) / 0.25)
        + 2.0 * jnp.exp(-jnp.square(vw_new - des_wz) / 0.05)
        - 3.5 * v_xy_sq
        - 2.5 * jnp.sum(jnp.square(xy_cmd_norm))
        - 1.5 * jnp.sum(jnp.abs(xy_cmd_norm))
    )

    # Mode 3: CLIMB_STAIRS (steer onto nearest stair & ascend straight, no crab-walking)
    on_stair_b = on_stair > 0.5
    on_stair_f = on_stair.astype(jnp.float32)
    progress_st = jnp.clip((st_d_prev - st_d_new) / (0.75 * HLC_DT), -0.5, 1.0)
    align_st = (vx_new * st_bx + vy_new * st_by) / jnp.maximum(0.65 * spd_scale, 0.25)
    v_st_ortho = -vx_new * st_by + vy_new * st_bx
    des_vw_st = jnp.clip(1.4 * jnp.arctan2(st_by, st_bx), -0.80, 0.80)
    climb_no_crab = ((st_bx > 0.5) & (obs_dist_new >= 0.40)).astype(jnp.float32)
    dz_up = jnp.maximum(0.0, z_new - z_prev)
    straight_st = (on_stair_b | (st_bx > 0.75)) & (obs_dist_new >= 0.60)
    stair_approach_fwd = ((stair_f > 0.5) & (obs_dist_new >= 0.40)).astype(jnp.float32)
    r_climb = (
        2.2 * progress_st
        + 1.0 * jnp.clip(align_st, -0.5, 1.0)
        + 1.5 * on_stair_f * jnp.clip(v_speed / 0.35, 0.0, 1.0)
        + 1.5 * stair_approach_fwd * jnp.clip(vx_new / 0.45, 0.0, 1.0)
        + 4.0 * dz_up
        + 0.8 * jnp.exp(-jnp.square(vw_new - des_vw_st) / 0.15)
        - 1.5 * v_st_ortho * v_st_ortho
        - 0.8 * jnp.abs(v_st_ortho)
        - 1.5 * climb_no_crab * (vy_new * vy_new)
        - 0.8 * climb_no_crab * jnp.abs(vy_new)
        - 0.9 * straight_st.astype(jnp.float32) * vw_sq
    )

    # Mode 4: EXPLORE (visit new cells + straight forward in open space, no crab-walking)
    front_clear = clean_ranges[0] >= 0.80
    open_exp = front_clear & (obs_dist_new >= 0.42)
    open_exp_vy = ((clean_ranges[0] >= 0.65) & (obs_dist_new >= 0.40)).astype(jnp.float32)
    r_explore = (
        2.5 * is_new_cell.astype(jnp.float32)
        + 0.8 * jnp.clip(vx_new / jnp.maximum(0.75 * spd_scale, 0.25), 0.0, 1.0)
        + r_hall_center
        - 2.5 * open_exp_vy * (vy_new * vy_new)
        - 1.5 * open_exp_vy * jnp.abs(vy_new)
        - 1.2 * open_exp_vy * jnp.abs(cmd[1] / 0.40)
        - 0.7 * open_exp.astype(jnp.float32) * vw_sq
    )

    r_mode = r_explore
    r_mode = jnp.where(mode == MODE_CLIMB_STAIRS, r_climb, r_mode)
    r_mode = jnp.where(mode == MODE_TURN, r_turn, r_mode)
    r_mode = jnp.where(mode == MODE_MOVE_DIR, r_move, r_mode)
    r_mode = jnp.where(mode == MODE_STOP, r_stop, r_mode)

    r_hall_move = jnp.where((des_clear >= 0.48) & (des_dx > 0.5), r_hall_center, jnp.float32(0.0))
    r_hall_center_applied = jnp.where(
        mode == MODE_EXPLORE,
        r_hall_center,
        jnp.where(mode == MODE_MOVE_DIR, r_hall_move, jnp.float32(0.0)),
    )
    mode_info = {
        "r_stop": r_stop,
        "r_move": r_move,
        "r_turn": r_turn,
        "r_climb": r_climb,
        "r_explore": r_explore,
        "mode": mode,
        "r_hall_center": r_hall_center_applied,
        "in_hallway": in_hallway.astype(jnp.float32),
    }
    return r_mode, mode_info


def compute_hlc_narrow_reward(
    intent: jax.Array,
    vx_new: jax.Array,
    vy_new: jax.Array,
    obs_dist_new: jax.Array,
    clean_ranges: jax.Array,
    terminated_bool: jax.Array,
    w_narrow_space: float,
) -> Tuple[jax.Array, jax.Array]:
    """Small shared reward for actively moving through genuine two-sided narrow spaces."""
    mode = jnp.argmax(intent[:5])
    is_moving_mode = (mode != MODE_STOP) & (mode != MODE_TURN)
    lat_left = jnp.min(clean_ranges[jnp.array([6, 7, 8, 9, 10, 11, 12], dtype=jnp.int32)])
    lat_right = jnp.min(clean_ranges[jnp.array([24, 25, 26, 27, 28, 29, 30], dtype=jnp.int32)])
    in_narrow = (
        (lat_left < 1.25)
        & (lat_right < 1.25)
        & ((lat_left + lat_right) < 2.20)
        & (obs_dist_new >= 0.25)
        & (~terminated_bool)
    )
    in_narrow_f = (is_moving_mode & in_narrow).astype(jnp.float32)
    v_speed = jnp.sqrt(vx_new * vx_new + vy_new * vy_new + 1.0e-8)
    move_fac = jnp.clip(v_speed / 0.45, 0.0, 1.0)
    return jnp.float32(w_narrow_space) * in_narrow_f * move_fac, in_narrow_f


@dataclass(frozen=True)
class HlcMapBank:
    """Pre-rasterized 2.5D map bank stored on GPU for zero-overhead Stage 1 rollouts."""

    world_z: jax.Array           # (M, NX, NY) float32
    world_cls: jax.Array         # (M, NX, NY) uint8
    world_obs_dist: jax.Array    # (M, NX, NY) float32
    world_stair_dist: jax.Array  # (M, NX, NY) float32
    world_stair_dir: jax.Array   # (M, NX, NY, 2) float32
    spawn_bank: jax.Array        # (M, MAX_SPAWNS_PER_MAP, 3) float32 (x, y, z)
    num_maps: int
    world_x_min: float = WORLD_X_MIN
    world_y_min: float = WORLD_Y_MIN
    world_nx: int = WORLD_NX
    world_ny: int = WORLD_NY
    novelty_res: float = NOVELTY_RES


def _fill_rect_world(
    grid_z: np.ndarray,
    grid_cls: np.ndarray,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    z_top: float,
    cls_val: int,
    override_cls: bool = False,
    x_min: float = WORLD_X_MIN,
    y_min: float = WORLD_Y_MIN,
) -> None:
    nx, ny = grid_z.shape
    ix0 = int(np.clip(np.floor((cx - hx - x_min) / WORLD_RES), 0, nx - 1))
    ix1 = int(np.clip(np.ceil((cx + hx - x_min) / WORLD_RES), 0, nx))
    iy0 = int(np.clip(np.floor((cy - hy - y_min) / WORLD_RES), 0, ny - 1))
    iy1 = int(np.clip(np.ceil((cy + hy - y_min) / WORLD_RES), 0, ny))
    if ix1 <= ix0 or iy1 <= iy0:
        return
    if override_cls:
        grid_cls[ix0:ix1, iy0:iy1] = cls_val
    else:
        mask = grid_cls[ix0:ix1, iy0:iy1] != CLS_OBSTACLE
        grid_cls[ix0:ix1, iy0:iy1] = np.where(mask, cls_val, CLS_OBSTACLE)
    grid_z[ix0:ix1, iy0:iy1] = np.maximum(grid_z[ix0:ix1, iy0:iy1], z_top)


def _finalize_map(
    grid_z: np.ndarray,
    grid_cls: np.ndarray,
    rng: np.random.Generator,
    x_min: float = WORLD_X_MIN,
    y_min: float = WORLD_Y_MIN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx, ny = grid_z.shape
    # Enforce solid outer perimeter border
    grid_cls[0:2, :] = CLS_OBSTACLE
    grid_cls[-2:, :] = CLS_OBSTACLE
    grid_cls[:, 0:2] = CLS_OBSTACLE
    grid_cls[:, -2:] = CLS_OBSTACLE

    obs_mask = grid_cls == CLS_OBSTACLE
    obs_dist = distance_transform_edt(~obs_mask).astype(np.float32) * WORLD_RES

    stair_mask = grid_cls == CLS_STAIR
    if np.any(stair_mask):
        stair_dist = distance_transform_edt(~stair_mask).astype(np.float32) * WORLD_RES
        # Off-stair direction: negative gradient of stair distance (steers toward nearest stair)
        gx_d, gy_d = np.gradient(stair_dist, WORLD_RES)
        dir_off = np.stack([-gx_d, -gy_d], axis=-1)
        norm_off = np.maximum(np.linalg.norm(dir_off, axis=-1, keepdims=True), 1.0e-5)
        dir_off = dir_off / norm_off

        # On-stair direction: positive gradient of terrain height (steers uphill!)
        z_smooth = grid_z.copy()
        gz_x, gz_y = np.gradient(z_smooth, WORLD_RES)
        dir_on = np.stack([gz_x, gz_y], axis=-1)
        norm_on = np.linalg.norm(dir_on, axis=-1, keepdims=True)
        dir_on = np.where(norm_on > 1.0e-3, dir_on / np.maximum(norm_on, 1.0e-5), dir_off)

        stair_dir = np.where(stair_mask[..., None], dir_on, dir_off).astype(np.float32)
    else:
        stair_dist = np.full((nx, ny), 10.0, dtype=np.float32)
        stair_dir = np.zeros((nx, ny, 2), dtype=np.float32)

    # Safe spawn cells (clear >= 0.38 m from any obstacle so narrow approaches are practiced)
    safe_ix, safe_iy = np.where(obs_dist >= 0.38)
    if len(safe_ix) == 0:
        safe_ix, safe_iy = np.where(obs_dist >= 0.25)
    idx = rng.integers(0, len(safe_ix), size=MAX_SPAWNS_PER_MAP)
    sel_x = safe_ix[idx]
    sel_y = safe_iy[idx]
    spawns = np.stack(
        [
            x_min + (sel_x + 0.5) * WORLD_RES,
            y_min + (sel_y + 0.5) * WORLD_RES,
            grid_z[sel_x, sel_y],
        ],
        axis=-1,
    ).astype(np.float32)
    return grid_z, grid_cls, obs_dist, stair_dist, stair_dir, spawns


def _rasterize_demo_apartment(
    xml_path: str, rng: np.random.Generator, auto_bounds: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, int]:
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    arena, _, _, _ = build_arena_from_mj_model(mj_model)
    if auto_bounds:
        min_x = min(b.cx - b.hx for b in arena.boxes)
        max_x = max(b.cx + b.hx for b in arena.boxes)
        min_y = min(b.cy - b.hy for b in arena.boxes)
        max_y = max(b.cy + b.hy for b in arena.boxes)
        x_min = float(np.floor(min_x / WORLD_RES) * WORLD_RES)
        y_min = float(np.floor(min_y / WORLD_RES) * WORLD_RES)
        nx = int(np.ceil((max_x - x_min) / WORLD_RES)) + 1
        ny = int(np.ceil((max_y - y_min) / WORLD_RES)) + 1
    else:
        x_min, y_min, nx, ny = WORLD_X_MIN, WORLD_Y_MIN, WORLD_NX, WORLD_NY

    grid_z = np.zeros((nx, ny), dtype=np.float32)
    grid_cls = np.full((nx, ny), CLS_FLAT, dtype=np.uint8)

    for b in arena.boxes:
        if b.name.startswith(("wall_", "obs_", "obj_")):
            _fill_rect_world(
                grid_z, grid_cls, b.cx, b.cy, b.hx, b.hy, b.z_top, CLS_OBSTACLE,
                override_cls=True, x_min=x_min, y_min=y_min,
            )
        elif b.name.startswith(("floor_upstairs", "floor_deck")):
            _fill_rect_world(
                grid_z, grid_cls, b.cx, b.cy, b.hx, b.hy, b.z_top, CLS_FLAT,
                override_cls=False, x_min=x_min, y_min=y_min,
            )
        else:
            _fill_rect_world(
                grid_z, grid_cls, b.cx, b.cy, b.hx, b.hy, b.z_top, CLS_STAIR,
                override_cls=False, x_min=x_min, y_min=y_min,
            )
    gz, gc, od, sd, sdir, sp = _finalize_map(grid_z, grid_cls, rng, x_min=x_min, y_min=y_min)
    return gz, gc, od, sd, sdir, sp, x_min, y_min, nx, ny


def _generate_procedural_map(
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid_z = np.zeros((WORLD_NX, WORLD_NY), dtype=np.float32)
    grid_cls = np.full((WORLD_NX, WORLD_NY), CLS_FLAT, dtype=np.uint8)

    # 1. Room divider walls with tight navigable doorways (55% narrow 0.90-1.35 m, 45% medium 1.35-1.90 m)
    n_walls = int(rng.integers(1, 4))
    for _ in range(n_walls):
        door_hw = float(rng.uniform(0.45, 0.675)) if rng.random() < 0.55 else float(rng.uniform(0.675, 0.95))
        if rng.random() < 0.6:
            wx = float(rng.uniform(-5.5, 8.5))
            door_y = float(rng.uniform(-5.0, 5.0))
            _fill_rect_world(grid_z, grid_cls, wx, -8.1, 0.14, max(0.2, (door_y - door_hw + 8.1)), 1.4, CLS_OBSTACLE, True)
            if door_y + door_hw < 7.8:
                _fill_rect_world(
                    grid_z, grid_cls, wx, 0.5 * (door_y + door_hw + 8.1), 0.14,
                    0.5 * (8.1 - (door_y + door_hw)), 1.4, CLS_OBSTACLE, True
                )
        else:
            wy = float(rng.uniform(-4.5, 4.5))
            door_x = float(rng.uniform(-5.5, 9.0))
            if door_x - door_hw > -9.6:
                _fill_rect_world(
                    grid_z, grid_cls, 0.5 * (-10.0 + (door_x - door_hw)), wy,
                    0.5 * ((door_x - door_hw) + 10.0), 0.14, 1.4, CLS_OBSTACLE, True
                )
            if door_x + door_hw < 13.6:
                _fill_rect_world(
                    grid_z, grid_cls, 0.5 * ((door_x + door_hw) + 14.0), wy,
                    0.5 * (14.0 - (door_x + door_hw)), 0.14, 1.4, CLS_OBSTACLE, True
                )

    # 1b. Narrow slalom pinch gates (1-3 traversable 0.92-1.28 m gaps between paired boxes)
    n_gates = int(rng.integers(1, 4))
    for _ in range(n_gates):
        gx = float(rng.uniform(-7.0, 10.5))
        gy = float(rng.uniform(-5.2, 5.2))
        gap_hw = float(rng.uniform(0.46, 0.64))
        bh = float(rng.uniform(0.35, 0.60))
        bw = float(rng.uniform(0.32, 0.55))
        if rng.random() < 0.5:
            # Vertical gap (open along Y, walls separated along Y)
            _fill_rect_world(grid_z, grid_cls, gx, gy, bw, gap_hw + 0.05, 0.0, CLS_FLAT, True)
            _fill_rect_world(grid_z, grid_cls, gx, gy + gap_hw + bh, bw, bh, 1.0, CLS_OBSTACLE, True)
            _fill_rect_world(grid_z, grid_cls, gx, gy - gap_hw - bh, bw, bh, 1.0, CLS_OBSTACLE, True)
        else:
            # Horizontal gap (open along X, walls separated along X)
            _fill_rect_world(grid_z, grid_cls, gx, gy, gap_hw + 0.05, bw, 0.0, CLS_FLAT, True)
            _fill_rect_world(grid_z, grid_cls, gx + gap_hw + bh, gy, bh, bw, 1.0, CLS_OBSTACLE, True)
            _fill_rect_world(grid_z, grid_cls, gx - gap_hw - bh, gy, bh, bw, 1.0, CLS_OBSTACLE, True)

    # 2. Random U-traps (teaches GRU dead-end escape)
    if rng.random() < 0.65:
        ux = float(rng.uniform(-6.0, 9.0))
        uy = float(rng.uniform(-4.5, 4.5))
        uh = float(rng.uniform(1.1, 1.7))
        _fill_rect_world(grid_z, grid_cls, ux, uy, 0.14, uh, 1.1, CLS_OBSTACLE, True)
        _fill_rect_world(grid_z, grid_cls, ux - 0.9, uy + uh, 0.9, 0.14, 1.1, CLS_OBSTACLE, True)
        _fill_rect_world(grid_z, grid_cls, ux - 0.9, uy - uh, 0.9, 0.14, 1.1, CLS_OBSTACLE, True)

    # 3. Pillars & furniture boxes
    n_obs = int(rng.integers(6, 16))
    for _ in range(n_obs):
        ox = float(rng.uniform(-8.5, 12.5))
        oy = float(rng.uniform(-6.6, 6.6))
        hx = float(rng.uniform(0.28, 0.85))
        hy = float(rng.uniform(0.28, 0.85))
        hz = float(rng.uniform(0.45, 1.35))
        _fill_rect_world(grid_z, grid_cls, ox, oy, hx, hy, hz, CLS_OBSTACLE, True)

    # 4. Always place 1-3 climbable multi-step staircases (clears obstacles on stair footprint)
    n_stairs = int(rng.integers(1, 4))
    for _ in range(n_stairs):
        sx = float(rng.uniform(-6.5, 9.5))
        sy = float(rng.uniform(-5.2, 5.2))
        half_w = float(rng.uniform(0.95, 1.45))
        n_steps = int(rng.integers(5, 9))
        tread = 0.30
        rise = float(rng.uniform(0.10, 0.15))
        # Clear approach pads so robot can actually enter and exit the staircase
        _fill_rect_world(grid_z, grid_cls, sx - 0.8, sy, 0.9, half_w + 0.3, 0.0, CLS_FLAT, True)
        _fill_rect_world(
            grid_z, grid_cls, sx + n_steps * tread + 0.8, sy, 0.9, half_w + 0.3, 0.0, CLS_FLAT, True
        )
        for k in range(n_steps):
            cx = sx + (k + 0.5) * tread
            _fill_rect_world(
                grid_z, grid_cls, cx, sy, 0.5 * tread, half_w, (k + 1) * rise, CLS_STAIR, True
            )
        # Optional side guard walls on half of the staircases (matches apartment stairwell)
        if rng.random() < 0.5:
            mid_x = sx + 0.5 * n_steps * tread
            len_h = 0.5 * n_steps * tread
            _fill_rect_world(
                grid_z, grid_cls, mid_x, sy + half_w + 0.16, len_h, 0.12, 1.3, CLS_OBSTACLE, True
            )
            _fill_rect_world(
                grid_z, grid_cls, mid_x, sy - half_w - 0.16, len_h, 0.12, 1.3, CLS_OBSTACLE, True
            )

    return _finalize_map(grid_z, grid_cls, rng)


def build_hlc_map_bank(
    num_maps: int = 64,
    demo_xml: str = "morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml",
    seed: int = 42,
) -> HlcMapBank:
    """Build GPU-resident bank with demo_apartment.xml at index 0 and procedural arenas 1..M-1."""
    rng = np.random.default_rng(seed)
    zs, clss, obsd, std, sdir, spawns = [], [], [], [], [], []
    m0_full = _rasterize_demo_apartment(demo_xml, rng, auto_bounds=(num_maps == 1))
    m0, x_min, y_min, nx, ny = m0_full[:6], m0_full[6], m0_full[7], m0_full[8], m0_full[9]
    for lst, arr in zip((zs, clss, obsd, std, sdir, spawns), m0):
        lst.append(arr)
    for _ in range(1, num_maps):
        mi = _generate_procedural_map(rng)
        for lst, arr in zip((zs, clss, obsd, std, sdir, spawns), mi):
            lst.append(arr)

    nov_res = float(max(NOVELTY_RES, max(nx, ny) * WORLD_RES / NOVELTY_NX))
    return HlcMapBank(
        world_z=jnp.asarray(np.stack(zs), dtype=jnp.float32),
        world_cls=jnp.asarray(np.stack(clss), dtype=jnp.uint8),
        world_obs_dist=jnp.asarray(np.stack(obsd), dtype=jnp.float32),
        world_stair_dist=jnp.asarray(np.stack(std), dtype=jnp.float32),
        world_stair_dir=jnp.asarray(np.stack(sdir), dtype=jnp.float32),
        spawn_bank=jnp.asarray(np.stack(spawns), dtype=jnp.float32),
        num_maps=num_maps,
        world_x_min=x_min,
        world_y_min=y_min,
        world_nx=nx,
        world_ny=ny,
        novelty_res=nov_res,
    )


@struct.dataclass
class HlcEnvConfig:
    """Stage 1 2.5D surrogate dynamics, sensor noise, and zero-goal reward weights."""

    episode_length: int = 400  # 40 s @ 10 Hz
    intent_interval_min: int = 40  # 4.0 s
    intent_interval_max: int = 75  # 7.5 s
    apartment_prob: float = 0.35

    # Dynamics & randomization
    lag_tau_range: Tuple[float, float] = (0.18, 0.35)
    vel_noise_xy: float = 0.04
    vel_noise_w: float = 0.05
    stair_speed_range: Tuple[float, float] = (0.75, 0.95)

    # Sensor noise
    ray_noise_std: float = 0.03
    ray_drop_prob: float = 0.03
    grid_z_noise_std: float = 0.02
    grid_drop_prob: float = 0.05

    # Reward weights (zero-goal, mode-conditioned, confident narrow-opening + smooth action rate)
    w_alive: float = 0.20
    w_termination: float = -10.0
    w_narrow_space: float = 0.60
    w_obs_margin: float = -0.5
    obs_margin_thresh: float = 0.30
    w_smooth: float = -1.5
    w_sign_flip: float = -1.2


@struct.dataclass
class HlcObs:
    """Deploy-time HLC observation bundle + privileged critic vector."""

    ego_grid: jax.Array    # (33, 33, 3) float32
    polar_rays: jax.Array  # (36, 1) float32
    proprio: jax.Array     # (6,) float32
    intent: jax.Array      # (9,) float32
    priv_state: jax.Array  # (6,) float32 (Critic only)


@struct.dataclass
class HlcEnvState:
    """Vectorizable Stage 1 surrogate environment state."""

    obs: HlcObs
    affordance_target: jax.Array  # (8,) float32
    reward: jax.Array
    done: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    map_id: jax.Array
    x: jax.Array
    y: jax.Array
    z: jax.Array
    yaw: jax.Array
    vx: jax.Array
    vy: jax.Array
    vw: jax.Array
    prev_cmd: jax.Array
    lag_tau: jax.Array
    stair_speed_fac: jax.Array
    intent: jax.Array
    next_intent_step: jax.Array
    visited: jax.Array  # (NOVELTY_NX, NOVELTY_NY) bool
    step_count: jax.Array
    rng: jax.Array
    metrics: Dict[str, jax.Array]


class HlcSurrogateEnv:
    """Fast pure-JAX 2.5D surrogate environment for Stage 1 HLC training."""

    def __init__(self, map_bank: HlcMapBank, cfg: HlcEnvConfig | None = None):
        self.maps = map_bank
        self.cfg = cfg if cfg is not None else HlcEnvConfig()

        # Precompute ego grid local XY offsets (33 x 33)
        coords = (jnp.arange(EGO_GRID_SIZE, dtype=jnp.float32) - 0.5 * (EGO_GRID_SIZE - 1)) * EGO_GRID_RES
        gx, gy = jnp.meshgrid(coords, coords, indexing="ij")
        self._ego_lx = gx  # (33, 33)
        self._ego_ly = gy  # (33, 33)
        self._ego_r = jnp.hypot(gx, gy)
        ego_ang = jnp.arctan2(gy, gx) % (2.0 * jnp.pi)
        self._ego_ray_idx = (
            jnp.round(ego_ang / (2.0 * jnp.pi / NUM_POLAR_RAYS)).astype(jnp.int32)
            % NUM_POLAR_RAYS
        )

        # Precompute polar ray angles and march distances
        ray_angles = jnp.arange(NUM_POLAR_RAYS, dtype=jnp.float32) * (2.0 * jnp.pi / NUM_POLAR_RAYS)
        self._ray_cos = jnp.cos(ray_angles)  # (36,)
        self._ray_sin = jnp.sin(ray_angles)  # (36,)
        self._march_d = (jnp.arange(POLAR_MARCH_STEPS, dtype=jnp.float32) + 1.0) * (
            POLAR_MAX_RANGE / POLAR_MARCH_STEPS
        )  # (40,)

        # 7-point oriented rectangular robot footprint (true ANYmal-C body envelope)
        self._fp_lx = jnp.array([0.0, 0.34, -0.34, 0.26, 0.26, -0.26, -0.26], dtype=jnp.float32)
        self._fp_ly = jnp.array([0.0, 0.0, 0.0, 0.21, -0.21, 0.21, -0.21], dtype=jnp.float32)

        # Affordance sector masks
        self._idx_f = jnp.array([33, 34, 35, 0, 1, 2, 3], dtype=jnp.int32)
        self._idx_l = jnp.array([6, 7, 8, 9, 10, 11, 12], dtype=jnp.int32)
        self._idx_b = jnp.array([15, 16, 17, 18, 19, 20, 21], dtype=jnp.int32)
        self._idx_r = jnp.array([24, 25, 26, 27, 28, 29, 30], dtype=jnp.int32)

        ego_ang_signed = jnp.arctan2(gy, gx)
        self._stair_cone_f = (self._ego_r <= 2.4) & (jnp.abs(ego_ang_signed) <= 0.785)
        self._stair_cone_l = (self._ego_r <= 2.4) & (ego_ang_signed > 0.785) & (ego_ang_signed <= 2.356)
        self._stair_cone_r = (self._ego_r <= 2.4) & (ego_ang_signed < -0.785) & (ego_ang_signed >= -2.356)

    def _world_to_idx(self, wx: jax.Array, wy: jax.Array) -> Tuple[jax.Array, jax.Array]:
        ix = jnp.clip(
            jnp.floor((wx - self.maps.world_x_min) / WORLD_RES).astype(jnp.int32),
            0,
            self.maps.world_nx - 1,
        )
        iy = jnp.clip(
            jnp.floor((wy - self.maps.world_y_min) / WORLD_RES).astype(jnp.int32),
            0,
            self.maps.world_ny - 1,
        )
        return ix, iy

    def _sample_intent(self, rng: jax.Array) -> jax.Array:
        """Sample balanced 5-mode LLM intent vector (9-D)."""
        k_mode, k_dir, k_trn, k_spd = jax.random.split(rng, 4)
        u = jax.random.uniform(k_mode, ())
        # 20% STOP | 28% MOVE_DIR | 20% TURN | 16% CLIMB_STAIRS | 16% EXPLORE
        mode = jnp.int32(MODE_EXPLORE)
        mode = jnp.where(u < 0.84, jnp.int32(MODE_CLIMB_STAIRS), mode)
        mode = jnp.where(u < 0.68, jnp.int32(MODE_TURN), mode)
        mode = jnp.where(u < 0.48, jnp.int32(MODE_MOVE_DIR), mode)
        mode = jnp.where(u < 0.20, jnp.int32(MODE_STOP), mode)

        onehot = jax.nn.one_hot(mode, 5, dtype=jnp.float32)

        # 35% straight ahead, 40% forward steering cone (+/-70 deg), 25% full 360 deg
        k_du, k_dc, k_da = jax.random.split(k_dir, 3)
        u_dir = jax.random.uniform(k_du, ())
        ang_cone = jax.random.uniform(k_dc, (), minval=-1.22, maxval=1.22)
        ang_full = jax.random.uniform(k_da, (), minval=-jnp.pi, maxval=jnp.pi)
        ang = jnp.where(u_dir < 0.35, jnp.float32(0.0), jnp.where(u_dir < 0.75, ang_cone, ang_full))
        des_dx = jnp.where(mode == MODE_MOVE_DIR, jnp.cos(ang), 0.0)
        des_dy = jnp.where(mode == MODE_MOVE_DIR, jnp.sin(ang), 0.0)

        k_ts, k_tm = jax.random.split(k_trn, 2)
        turn_s = jnp.where(jax.random.uniform(k_ts, ()) < 0.5, -1.0, 1.0)
        turn_m = jax.random.uniform(k_tm, (), minval=0.55, maxval=1.00)
        des_turn = jnp.where(mode == MODE_TURN, turn_s * turn_m, 0.0)
        spd = jnp.where(
            mode == MODE_STOP,
            0.0,
            jax.random.uniform(k_spd, (), minval=0.45, maxval=1.00),
        )
        return jnp.concatenate(
            [onehot, jnp.array([des_dx, des_dy, des_turn, spd], dtype=jnp.float32)], axis=0
        )

    def _compute_sensors(
        self,
        map_id: jax.Array,
        x: jax.Array,
        y: jax.Array,
        z: jax.Array,
        yaw: jax.Array,
        vx: jax.Array,
        vy: jax.Array,
        vw: jax.Array,
        prev_cmd: jax.Array,
        intent: jax.Array,
        rng: jax.Array,
    ) -> Tuple[HlcObs, jax.Array, jax.Array]:
        k_rn, k_rd, k_gn, k_gd = jax.random.split(rng, 4)
        wz_map = self.maps.world_z[map_id]
        wc_map = self.maps.world_cls[map_id]
        obs_dist_map = self.maps.world_obs_dist[map_id]
        stair_dist_map = self.maps.world_stair_dist[map_id]
        stair_dir_map = self.maps.world_stair_dir[map_id]

        c_y = jnp.cos(yaw)
        s_y = jnp.sin(yaw)

        # 1. 36-ray polar LiDAR ring (hits CLS_OBSTACLE only; passes cleanly over climbable stairs)
        ray_ang_w = yaw + jnp.arange(NUM_POLAR_RAYS, dtype=jnp.float32) * (
            2.0 * jnp.pi / NUM_POLAR_RAYS
        )
        rx = x + self._march_d[None, :] * jnp.cos(ray_ang_w)[:, None]  # (36, 40)
        ry = y + self._march_d[None, :] * jnp.sin(ray_ang_w)[:, None]
        rix, riy = self._world_to_idx(rx, ry)
        hit = wc_map[rix, riy] == CLS_OBSTACLE
        hit_any = jnp.any(hit, axis=1)
        first_hit_idx = jnp.argmax(hit.astype(jnp.int32), axis=1)
        clean_ranges = jnp.where(hit_any, self._march_d[first_hit_idx], POLAR_MAX_RANGE)

        noisy_ranges = jnp.clip(
            clean_ranges + jax.random.normal(k_rn, (NUM_POLAR_RAYS,)) * self.cfg.ray_noise_std,
            0.0,
            POLAR_MAX_RANGE,
        )
        drop_ray = jax.random.uniform(k_rd, (NUM_POLAR_RAYS,)) < self.cfg.ray_drop_prob
        polar_rays = jnp.where(drop_ray, POLAR_MAX_RANGE, noisy_ranges) / POLAR_MAX_RANGE

        # 2. 33x33x3 yaw-aligned local ego grid with line-of-sight shadow masking
        wx_g = x + c_y * self._ego_lx - s_y * self._ego_ly
        wy_g = y + s_y * self._ego_lx + c_y * self._ego_ly
        gix, giy = self._world_to_idx(wx_g, wy_g)
        cell_z = wz_map[gix, giy]
        cell_cls = wc_map[gix, giy]

        # Shadow cells lying behind a polar obstacle hit
        ray_d_for_cell = clean_ranges[self._ego_ray_idx]
        shadowed = self._ego_r > (ray_d_for_cell + 0.25)
        k_gd, k_dil = jax.random.split(k_gd)
        dropped = jax.random.uniform(k_gd, (EGO_GRID_SIZE, EGO_GRID_SIZE)) < self.cfg.grid_drop_prob
        unknown = shadowed | dropped

        rel_z = (cell_z - z) + jax.random.normal(k_gn, (EGO_GRID_SIZE, EGO_GRID_SIZE)) * self.cfg.grid_z_noise_std
        ch0 = jnp.where(unknown, 0.0, jnp.clip(rel_z / 1.5, -1.0, 1.0))
        ch1 = jnp.where(unknown, 0.0, (cell_cls == CLS_STAIR).astype(jnp.float32))
        ch2 = jnp.where(unknown, 0.5, (cell_cls == CLS_OBSTACLE).astype(jnp.float32))
        # Sim-to-real wall-inflation augmentation (25%): 1-cell 3x3 dilation matches elevation_map_cpp face thickening
        do_dil = jax.random.uniform(k_dil, ()) < 0.25
        obs_mask = (ch2 > 0.75).astype(jnp.float32)
        obs_dil = jax.lax.reduce_window(
            obs_mask,
            0.0,
            jax.lax.max,
            window_dimensions=(3, 3),
            window_strides=(1, 1),
            padding="SAME",
        )
        ch2 = jnp.where(do_dil & (obs_dil > 0.5) & (self._ego_r >= 0.60), 1.0, ch2)
        ego_grid = jnp.stack([ch0, ch1, ch2], axis=-1).astype(jnp.float32)

        # 3. Ground-truth 8-D LLM Spatial Affordance targets (computed from CLEAN geometry)
        clear_f = (jnp.min(clean_ranges[self._idx_f]) >= 0.75).astype(jnp.float32)
        clear_l = (jnp.min(clean_ranges[self._idx_l]) >= 0.75).astype(jnp.float32)
        clear_r = (jnp.min(clean_ranges[self._idx_r]) >= 0.75).astype(jnp.float32)
        clear_b = (jnp.min(clean_ranges[self._idx_b]) >= 0.75).astype(jnp.float32)

        is_vis_stair = (cell_cls == CLS_STAIR) & (~shadowed)
        stair_f = jnp.any(is_vis_stair & self._stair_cone_f).astype(jnp.float32)
        stair_l = jnp.any(is_vis_stair & self._stair_cone_l).astype(jnp.float32)
        stair_r = jnp.any(is_vis_stair & self._stair_cone_r).astype(jnp.float32)

        mode = jnp.argmax(intent[:5])
        des_ang = jnp.arctan2(intent[6], intent[5]) % (2.0 * jnp.pi)
        des_r_idx = jnp.round(des_ang / (2.0 * jnp.pi / NUM_POLAR_RAYS)).astype(jnp.int32) % NUM_POLAR_RAYS
        move_blocked = (mode == MODE_MOVE_DIR) & (clean_ranges[des_r_idx] < 0.55)
        boxed_in = (clear_f < 0.5) & (clear_l < 0.5) & (clear_r < 0.5)
        blocked = (move_blocked | boxed_in).astype(jnp.float32)
        affordance_target = jnp.array(
            [clear_f, clear_l, clear_r, clear_b, stair_f, stair_l, stair_r, blocked],
            dtype=jnp.float32,
        )

        # 4. Proprioception (6-D) & Privileged critic state (6-D)
        proprio = jnp.array([vx, vy, vw, prev_cmd[0], prev_cmd[1], prev_cmd[2]], dtype=jnp.float32)

        ix_c, iy_c = self._world_to_idx(x, y)
        obs_d = obs_dist_map[ix_c, iy_c]
        st_d = stair_dist_map[ix_c, iy_c]
        st_dir_w = stair_dir_map[ix_c, iy_c]
        st_bx = c_y * st_dir_w[0] + s_y * st_dir_w[1]
        st_by = -s_y * st_dir_w[0] + c_y * st_dir_w[1]
        on_stair = (wc_map[ix_c, iy_c] == CLS_STAIR).astype(jnp.float32)
        priv_state = jnp.array(
            [jnp.clip(obs_d / 3.0, 0.0, 2.0), jnp.clip(st_d / 5.0, 0.0, 2.0), st_bx, st_by, on_stair, blocked],
            dtype=jnp.float32,
        )

        obs = HlcObs(
            ego_grid=ego_grid,
            polar_rays=polar_rays[:, None],
            proprio=proprio,
            intent=intent,
            priv_state=priv_state,
        )
        return obs, affordance_target, clean_ranges

    def _visit_idx(self, x: jax.Array, y: jax.Array) -> Tuple[jax.Array, jax.Array]:
        vx = jnp.clip(
            jnp.floor((x - self.maps.world_x_min) / self.maps.novelty_res).astype(jnp.int32),
            0,
            NOVELTY_NX - 1,
        )
        vy = jnp.clip(
            jnp.floor((y - self.maps.world_y_min) / self.maps.novelty_res).astype(jnp.int32),
            0,
            NOVELTY_NY - 1,
        )
        return vx, vy

    def reset(self, rng: jax.Array) -> HlcEnvState:
        rng, k_map, k_sp, k_yaw, k_lag, k_st, k_int, k_idt, k_sen = jax.random.split(rng, 9)

        use_apt = jax.random.uniform(k_map, ()) < self.cfg.apartment_prob
        k_mp = jax.random.fold_in(k_map, 1)
        max_id = max(2, self.maps.num_maps)
        rand_id = jax.random.randint(k_mp, (), 1, max_id, dtype=jnp.int32)
        map_id = jnp.where(
            use_apt | (self.maps.num_maps <= 1),
            jnp.int32(0),
            rand_id,
        )
        sp_idx = jax.random.randint(k_sp, (), 0, MAX_SPAWNS_PER_MAP, dtype=jnp.int32)
        spawn = self.maps.spawn_bank[map_id, sp_idx]
        x, y, z = spawn[0], spawn[1], spawn[2]
        yaw = jax.random.uniform(k_yaw, (), minval=-jnp.pi, maxval=jnp.pi)

        lag_tau = jax.random.uniform(
            k_lag, (), minval=self.cfg.lag_tau_range[0], maxval=self.cfg.lag_tau_range[1]
        )
        stair_speed_fac = jax.random.uniform(
            k_st, (), minval=self.cfg.stair_speed_range[0], maxval=self.cfg.stair_speed_range[1]
        )
        intent = self._sample_intent(k_int)
        next_intent_step = jax.random.randint(
            k_idt, (), minval=self.cfg.intent_interval_min, maxval=self.cfg.intent_interval_max + 1
        )

        zero_f = jnp.float32(0.0)
        prev_cmd = jnp.zeros(3, dtype=jnp.float32)
        visited = jnp.zeros((NOVELTY_NX, NOVELTY_NY), dtype=jnp.bool_)
        vix, viy = self._visit_idx(x, y)
        visited = visited.at[vix, viy].set(True)

        obs, aff_target, _ = self._compute_sensors(
            map_id, x, y, z, yaw, zero_f, zero_f, zero_f, prev_cmd, intent, k_sen
        )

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

        return HlcEnvState(
            obs=obs,
            affordance_target=aff_target,
            reward=zero_f,
            done=zero_f,
            terminated=zero_f,
            truncated=zero_f,
            map_id=map_id,
            x=x,
            y=y,
            z=z,
            yaw=yaw,
            vx=zero_f,
            vy=zero_f,
            vw=zero_f,
            prev_cmd=prev_cmd,
            lag_tau=lag_tau,
            stair_speed_fac=stair_speed_fac,
            intent=intent,
            next_intent_step=next_intent_step,
            visited=visited,
            step_count=jnp.int32(0),
            rng=rng,
            metrics=metrics,
        )

    def step(self, state: HlcEnvState, raw_action: jax.Array) -> HlcEnvState:
        rng, k_nv, k_nw, k_int, k_idt, k_sen, k_rst = jax.random.split(state.rng, 7)

        cmd = map_hlc_action(raw_action)
        wz_map = self.maps.world_z[state.map_id]
        wc_map = self.maps.world_cls[state.map_id]
        obs_dist_map = self.maps.world_obs_dist[state.map_id]
        stair_dist_map = self.maps.world_stair_dist[state.map_id]
        stair_dir_map = self.maps.world_stair_dir[state.map_id]

        # 1. Realistic first-order velocity lag + stair slowdown + tracking noise
        ix_prev, iy_prev = self._world_to_idx(state.x, state.y)
        on_stair_prev = wc_map[ix_prev, iy_prev] == CLS_STAIR
        speed_mult = jnp.where(on_stair_prev, state.stair_speed_fac, 1.0)
        alpha = HLC_DT / jnp.maximum(state.lag_tau, HLC_DT)

        noise_xy = jax.random.normal(k_nv, (2,)) * self.cfg.vel_noise_xy
        noise_w = jax.random.normal(k_nw, ()) * self.cfg.vel_noise_w
        vx_new = state.vx + alpha * (cmd[0] * speed_mult - state.vx) + noise_xy[0]
        vy_new = state.vy + alpha * (cmd[1] * speed_mult - state.vy) + noise_xy[1]
        vw_new = state.vw + alpha * (cmd[2] - state.vw) + noise_w

        yaw_new = state.yaw + vw_new * HLC_DT
        yaw_new = jnp.arctan2(jnp.sin(yaw_new), jnp.cos(yaw_new))
        c_y = jnp.cos(yaw_new)
        s_y = jnp.sin(yaw_new)

        x_new = state.x + (c_y * vx_new - s_y * vy_new) * HLC_DT
        y_new = state.y + (s_y * vx_new + c_y * vy_new) * HLC_DT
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

        # 2. 7-point oriented rectangular footprint collision check against obstacles
        fp_wx = x_new + c_y * self._fp_lx - s_y * self._fp_ly
        fp_wy = y_new + s_y * self._fp_lx + c_y * self._fp_ly
        fp_ix, fp_iy = self._world_to_idx(fp_wx, fp_wy)
        ix_c, iy_c = self._world_to_idx(x_new, y_new)

        obs_dist = obs_dist_map[ix_c, iy_c]
        collided = jnp.any(wc_map[fp_ix, fp_iy] == CLS_OBSTACLE) | (obs_dist < 0.24)
        z_new = jnp.where(collided, state.z, wz_map[ix_c, iy_c])
        on_stair = wc_map[ix_c, iy_c] == CLS_STAIR

        # 3. Novelty tracking for EXPLORE mode
        vix, viy = self._visit_idx(x_new, y_new)
        is_new_cell = (~state.visited[vix, viy]) & (~collided)
        visited_new = state.visited.at[vix, viy].set(True)

        # 4. Compute sensors at new state & current intent
        next_step = state.step_count + 1
        do_resample = next_step >= state.next_intent_step
        new_intent = self._sample_intent(k_int)
        next_intent = jnp.where(do_resample, new_intent, state.intent)
        next_int_step = jnp.where(
            do_resample,
            next_step + jax.random.randint(
                k_idt, (), minval=self.cfg.intent_interval_min, maxval=self.cfg.intent_interval_max + 1
            ),
            state.next_intent_step,
        )

        next_obs, aff_target, clean_ranges = self._compute_sensors(
            state.map_id, x_new, y_new, z_new, yaw_new, vx_new, vy_new, vw_new, cmd, next_intent, k_sen
        )

        # 5. Zero-Goal Mode-Conditioned Rewards (evaluated against the intent ACTIVE during this step)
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
            z_prev=state.z,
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
            idx_f=self._idx_f,
            stair_f=aff_target[4],
        )

        # Shared safety & smoothness (tight soft obstacle margin excludes climbable stairs!)
        terminated_bool = collided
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
        r_term = jnp.where(terminated_bool, jnp.float32(self.cfg.w_termination), jnp.float32(0.0))

        reward = (self.cfg.w_alive + r_mode + r_narrow + r_margin + r_smooth + r_sign_flip) * HLC_DT + r_term

        truncated_bool = (next_step >= self.cfg.episode_length) & (~terminated_bool)
        done_bool = terminated_bool | truncated_bool

        # Branchless auto-reset
        rst = self.reset(k_rst)

        def sel(r_v, c_v):
            return jnp.where(done_bool, r_v, c_v)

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

        return HlcEnvState(
            obs=next_obs_merged,
            affordance_target=sel(rst.affordance_target, aff_target),
            reward=reward,
            done=done_bool.astype(jnp.float32),
            terminated=terminated_bool.astype(jnp.float32),
            truncated=truncated_bool.astype(jnp.float32),
            map_id=sel(rst.map_id, state.map_id),
            x=sel(rst.x, x_new),
            y=sel(rst.y, y_new),
            z=sel(rst.z, z_new),
            yaw=sel(rst.yaw, yaw_new),
            vx=sel(rst.vx, vx_new),
            vy=sel(rst.vy, vy_new),
            vw=sel(rst.vw, vw_new),
            prev_cmd=sel(rst.prev_cmd, cmd),
            lag_tau=sel(rst.lag_tau, state.lag_tau),
            stair_speed_fac=sel(rst.stair_speed_fac, state.stair_speed_fac),
            intent=sel(rst.intent, next_intent),
            next_intent_step=sel(rst.next_intent_step, next_int_step),
            visited=sel(rst.visited, visited_new),
            step_count=sel(rst.step_count, next_step),
            rng=rng,
            metrics=metrics,
        )
