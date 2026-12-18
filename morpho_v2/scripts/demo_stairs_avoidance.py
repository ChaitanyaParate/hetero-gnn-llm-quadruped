"""Live CPU ONNX Runtime demo: 3D LiDAR + Obstacle Avoidance + Stair Climbing.

Loads `demo_apartment.xml` (two-story house with downstairs obstacles, 8-step
14 cm staircase, upstairs divider, and target objects) and drives ANYmal-C
using `morpho_v2/exported/policy.onnx` on CPU `onnxruntime` (~0.1-0.3 ms/step).

Perception & Navigation Loop:
  - 50 Hz Policy Control: reads proprioception + 9x7 heightscan from the rolling
    elevation map and steps CPU ONNX Runtime `policy.onnx`.
  - 10 Hz 3D LiDAR (16x120 `mj_multiRay`, `geomgroup=[1,0,0,0,0,0]`): updates a
    35x35 (0.15 m) RollingElevationMap and classifies cells via reachability BFS:
      * FLAT (0)           : step height <= 0.06 m
      * STAIR (1, ORANGE)  : connected step height 0.06 < dz <= 0.22 m
      * OBSTACLE (2, RED)  : unreachable high structure (walls, pillar, crates)
  - TraversabilityNavigator: runs 8-connected Dijkstra on the inflated 35x35
    cost grid to steer around obstacles (YELLOW arrow) and climb stairs to the
    upstairs goal object (GREEN beacon).

Usage:
    python -m morpho_v2.scripts.demo_stairs_avoidance
    python -m morpho_v2.scripts.demo_stairs_avoidance --goal-object chair
    python -m morpho_v2.scripts.demo_stairs_avoidance --goal-xy 8.5,0.2
"""

from __future__ import annotations

import argparse
from collections import deque
import heapq
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

from morpho_v2.rl import StaticGraphSpec
from morpho_v2.rl.terrain_arena import NOMINAL_BASE_Z, build_scan_offsets
from morpho_v2.scripts.export_onnx import build_onnx_inputs_from_obs


UPSTAIRS_OBJECTS: Dict[str, Tuple[float, float]] = {
    "backpack": (11.8, 0.3),
    "chair": (11.4, 5.4),
    "plant": (11.9, -5.3),
    "cone": (7.8, -1.6),
}


def quat_rotate_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """World-to-body rotation for MuJoCo quaternion [w, x, y, z]."""
    w = q[0]
    u = -q[1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_to_yaw_np(q: np.ndarray) -> float:
    """Extract yaw angle (radians) from MuJoCo quaternion [w, x, y, z]."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def build_lidar_ray_dirs(
    n_elev: int = 16,
    n_azim: int = 120,
    elev_max_deg: float = 15.0,
    elev_min_deg: float = -65.0,
) -> np.ndarray:
    """Local unit ray directions `(n_elev * n_azim, 3)` matching Mid-360 pitched FOV."""
    elevs = np.radians(np.linspace(elev_max_deg, elev_min_deg, n_elev))
    azims = np.linspace(-np.pi, np.pi, n_azim, endpoint=False)
    ee, aa = np.meshgrid(elevs, azims, indexing="ij")
    cos_e = np.cos(ee)
    dirs = np.stack([cos_e * np.cos(aa), cos_e * np.sin(aa), np.sin(ee)], axis=-1)
    return dirs.reshape(-1, 3).astype(np.float64)


class RollingElevationMap:
    """Robot-centered 35x35 (0.15 m) 2.5D elevation & traversability grid."""

    CELL_UNKNOWN = -1
    CELL_FLAT = 0
    CELL_STAIR = 1
    CELL_OBSTACLE = 2

    def __init__(self, grid_size: int = 35, resolution: float = 0.15) -> None:
        self.grid_size = grid_size
        self.half = grid_size // 2
        self.res = resolution
        self.fine_factor = 3
        self.fine_res = resolution / float(self.fine_factor)  # 0.05 m for crisp stair edges
        self.fine_size = grid_size * self.fine_factor           # 105 x 105
        self.origin_ix = 0
        self.origin_iy = 0
        self.initialized = False

        self.fine_z_map = np.full((self.fine_size, self.fine_size), np.nan, dtype=np.float32)
        self.z_map = np.full((grid_size, grid_size), np.nan, dtype=np.float32)
        self.cls_map = np.full((grid_size, grid_size), self.CELL_UNKNOWN, dtype=np.int32)
        self.z_support = 0.0

        self._geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self._geomid_buf = np.empty(16 * 120, dtype=np.int32)
        self._dist_buf = np.empty(16 * 120, dtype=np.float64)

    def _shift_to(self, new_ox: int, new_oy: int) -> None:
        if not self.initialized:
            self.origin_ix = new_ox
            self.origin_iy = new_oy
            self.initialized = True
            return
        dx = new_ox - self.origin_ix
        dy = new_oy - self.origin_iy
        if dx == 0 and dy == 0:
            return
        F = self.fine_size
        fdx = dx * self.fine_factor
        fdy = dy * self.fine_factor
        new_fz = np.full((F, F), np.nan, dtype=np.float32)
        src_x0 = max(0, fdx)
        src_x1 = min(F, F + fdx)
        src_y0 = max(0, fdy)
        src_y1 = min(F, F + fdy)
        if src_x0 < src_x1 and src_y0 < src_y1:
            dst_x0 = src_x0 - fdx
            dst_x1 = src_x1 - fdx
            dst_y0 = src_y0 - fdy
            dst_y1 = src_y1 - fdy
            new_fz[dst_x0:dst_x1, dst_y0:dst_y1] = self.fine_z_map[
                src_x0:src_x1, src_y0:src_y1
            ]
        self.fine_z_map = new_fz
        self.origin_ix = new_ox
        self.origin_iy = new_oy

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(np.floor(x / self.res)) - self.origin_ix + self.half
        iy = int(np.floor(y / self.res)) - self.origin_iy + self.half
        return ix, iy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        wx = (gx - self.half + self.origin_ix + 0.5) * self.res
        wy = (gy - self.half + self.origin_iy + 0.5) * self.res
        return float(wx), float(wy)

    def update_from_lidar(
        self,
        m: mujoco.MjModel,
        d: mujoco.MjData,
        lidar_site_id: int,
        robot_xy: np.ndarray,
        robot_z: float,
        local_ray_dirs: np.ndarray,
    ) -> int:
        """Cast 3D LiDAR rays, update rolling elevation cells, and classify traversability."""
        new_ox = int(np.floor(float(robot_xy[0]) / self.res))
        new_oy = int(np.floor(float(robot_xy[1]) / self.res))
        self._shift_to(new_ox, new_oy)

        lidar_pos = d.site_xpos[lidar_site_id].astype(np.float64)
        lidar_mat = d.site_xmat[lidar_site_id].reshape(3, 3).astype(np.float64)
        world_dirs = np.ascontiguousarray(local_ray_dirs @ lidar_mat.T)
        nray = world_dirs.shape[0]

        mujoco.mj_multiRay(
            m,
            d,
            lidar_pos,
            world_dirs.reshape(-1),
            self._geomgroup,
            True,
            -1,
            self._geomid_buf,
            self._dist_buf,
            None,
            nray,
            12.0,
        )

        valid = (self._geomid_buf >= 0) & (self._dist_buf > 0.22) & (self._dist_buf < 12.0)
        if not np.any(valid):
            return 0

        pts = lidar_pos[None, :] + self._dist_buf[valid, None] * world_dirs[valid]
        # Ignore hits far above robot height (e.g. upper walls blocking high rays shouldn't overflow heightscan,
        # while still registering wall obstacles up to +1.5 m above base)
        pts = pts[pts[:, 2] < (robot_z + 1.5)]
        if pts.shape[0] == 0:
            return 0

        fine_x0 = float(self.origin_ix - self.half) * self.res
        fine_y0 = float(self.origin_iy - self.half) * self.res
        fx = np.floor((pts[:, 0] - fine_x0) / self.fine_res).astype(np.int32)
        fy = np.floor((pts[:, 1] - fine_y0) / self.fine_res).astype(np.int32)
        F = self.fine_size
        G = self.grid_size
        inb = (fx >= 0) & (fx < F) & (fy >= 0) & (fy < F)
        fx, fy, gz = fx[inb], fy[inb], pts[inb, 2].astype(np.float32)

        fine_sweep_max = np.full((F, F), -np.inf, dtype=np.float32)
        np.maximum.at(fine_sweep_max, (fx, fy), gz)
        hit_mask = np.isfinite(fine_sweep_max)
        self.fine_z_map[hit_mask] = fine_sweep_max[hit_mask]

        # Downsample 3x3 fine blocks -> 35x35 (0.15 m) coarse map for fast BFS & Dijkstra
        blocks = self.fine_z_map.reshape(G, self.fine_factor, G, self.fine_factor)
        b_max = np.max(np.where(np.isfinite(blocks), blocks, -np.inf), axis=(1, 3))
        self.z_map = np.where(np.isfinite(b_max), b_max, np.nan)

        # Estimate local support plane height under the robot footprint
        c = self.half
        patch = self.z_map[max(0, c - 2) : c + 3, max(0, c - 2) : c + 3]
        patch_valid = patch[np.isfinite(patch) & (patch < robot_z - 0.20)]
        if patch_valid.size > 0:
            self.z_support = float(np.median(patch_valid))
        else:
            self.z_support = float(robot_z - 0.56)

        self._classify_traversability()
        return int(pts.shape[0])

    def _classify_traversability(self) -> None:
        G = self.grid_size
        z = self.z_map
        finite = np.isfinite(z)
        self.cls_map.fill(self.CELL_UNKNOWN)

        # Compute lowest 8-neighbor height to detect local step risers (0.06 < dz <= 0.22 m)
        z_pad = np.pad(np.where(finite, z, np.inf), 1, mode="constant", constant_values=np.inf)
        nb_min = np.full((G, G), np.inf, dtype=np.float32)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb_min = np.minimum(nb_min, z_pad[1 + dx : 1 + dx + G, 1 + dy : 1 + dy + G])
        local_step = np.where(finite & np.isfinite(nb_min), np.maximum(0.0, z - nb_min), 0.0)

        # Connected-component reachability from robot center allowing steps <= 0.22 m
        c = self.half
        visited = np.zeros((G, G), dtype=bool)
        q: deque[Tuple[int, int]] = deque()
        if finite[c, c] and abs(float(z[c, c]) - self.z_support) <= 0.30:
            visited[c, c] = True
            q.append((c, c))
        else:
            # Seed from nearby walkable ground cell around robot center
            for rx in range(max(0, c - 2), min(G, c + 3)):
                for ry in range(max(0, c - 2), min(G, c + 3)):
                    if finite[rx, ry] and abs(float(z[rx, ry]) - self.z_support) <= 0.25:
                        visited[rx, ry] = True
                        q.append((rx, ry))

        while q:
            cx, cy = q.popleft()
            zc = float(z[cx, cy])
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < G and 0 <= ny < G and not visited[nx, ny] and finite[nx, ny]:
                    if abs(float(z[nx, ny]) - zc) <= 0.22:
                        visited[nx, ny] = True
                        q.append((nx, ny))

        # Assign classes:
        # - Unreachable high cells (walls, pillars, tables, crates, dividers) -> OBSTACLE (2)
        # - Reachable cells with 0.06 < local_step <= 0.22 m -> STAIR (1)
        # - Other reachable finite cells -> FLAT (0)
        stair_mask = visited & (local_step > 0.06) & (local_step <= 0.22)
        obs_mask = finite & (~visited) & (z > (self.z_support + 0.25))
        # Also catch isolated single-cell spikes or steep ledges adjacent to floor
        steep_jump = finite & (local_step > 0.25)

        self.cls_map[visited] = self.CELL_FLAT
        self.cls_map[stair_mask] = self.CELL_STAIR
        self.cls_map[obs_mask | steep_jump] = self.CELL_OBSTACLE

    def extract_heightscan_63(
        self,
        robot_xy: np.ndarray,
        robot_z: float,
        robot_yaw: float,
        scan_offsets_local: np.ndarray,
    ) -> np.ndarray:
        """Sample the 9x7 (63-D) actor terrain heightscan purely from the LiDAR map."""
        cy, sy = np.cos(robot_yaw), np.sin(robot_yaw)
        wx = robot_xy[0] + cy * scan_offsets_local[:, 0] - sy * scan_offsets_local[:, 1]
        wy = robot_xy[1] + sy * scan_offsets_local[:, 0] + cy * scan_offsets_local[:, 1]

        fine_x0 = float(self.origin_ix - self.half) * self.res
        fine_y0 = float(self.origin_iy - self.half) * self.res
        fx = np.floor((wx - fine_x0) / self.fine_res).astype(np.int32)
        fy = np.floor((wy - fine_y0) / self.fine_res).astype(np.int32)
        F = self.fine_size
        inb = (fx >= 0) & (fx < F) & (fy >= 0) & (fy < F)

        z_sampled = np.full((scan_offsets_local.shape[0],), self.z_support, dtype=np.float32)
        valid_idx = np.where(inb)[0]
        if valid_idx.size > 0:
            fx_v, fy_v = fx[valid_idx], fy[valid_idx]
            vals = self.fine_z_map[fx_v, fy_v]
            ok = np.isfinite(vals)
            z_sampled[valid_idx[ok]] = vals[ok]
            # Fallback unseen 5 cm cells to enclosing 15 cm coarse cell
            miss_idx = valid_idx[~ok]
            if miss_idx.size > 0:
                cvals = self.z_map[fx[miss_idx] // self.fine_factor, fy[miss_idx] // self.fine_factor]
                cok = np.isfinite(cvals)
                z_sampled[miss_idx[cok]] = cvals[cok]

        rel_h = (robot_z - z_sampled) - NOMINAL_BASE_Z
        return np.clip(rel_h, -1.0, 1.0).astype(np.float32)


class TraversabilityNavigator:
    """Inflated 8-connected Dijkstra local planner for obstacles + staircases."""

    def __init__(self, goal_xy: Tuple[float, float], staircase: str = "main") -> None:
        self.final_goal = np.array(goal_xy, dtype=np.float32)
        self.staircase = staircase
        # Multi-floor apartment route: downstairs -> selected stairwell -> stair crest -> target
        if staircase == "north":
            self.waypoints = [
                np.array([3.0, 5.5], dtype=np.float32),
                np.array([6.8, 5.5], dtype=np.float32),
                self.final_goal,
            ]
        else:
            self.waypoints = [
                np.array([3.6, 0.0], dtype=np.float32),
                np.array([6.8, 0.0], dtype=np.float32),
                self.final_goal,
            ]
        self.wp_idx = 0
        self.last_path_world: List[Tuple[float, float]] = []
        self.last_lookahead_world: Optional[Tuple[float, float]] = None

    def _active_waypoint(self, robot_xy: np.ndarray, robot_z: float) -> Tuple[np.ndarray, str]:
        if self.wp_idx == 0:
            if self.staircase == "north":
                entered = robot_xy[0] > 2.80 and abs(robot_xy[1] - 5.5) < 1.15
            else:
                entered = robot_xy[0] > 3.35 and abs(robot_xy[1]) < 1.35
            if entered:
                self.wp_idx = 1
                print(
                    f"[NAV] Entered {self.staircase} stairwell -> aligning to climb 8 stairs!"
                )
        if self.wp_idx == 1:
            if robot_xy[0] > 6.55 and robot_z > 1.45:
                self.wp_idx = 2
                print(
                    f"[NAV] Reached 2nd floor! Navigating around divider to ({self.final_goal[0]:.1f}, {self.final_goal[1]:.1f})"
                )

        if self.wp_idx == 0:
            mode = "AVOID_DOWNSTAIRS"
        elif self.wp_idx == 1:
            mode = "CLIMB_STAIRS"
        else:
            dist = float(np.linalg.norm(self.final_goal - robot_xy))
            mode = "GOAL_REACHED" if dist < 0.55 else "AVOID_UPSTAIRS"
        return self.waypoints[self.wp_idx], mode

    def compute_command(
        self,
        elev_map: RollingElevationMap,
        robot_xy: np.ndarray,
        robot_z: float,
        robot_yaw: float,
    ) -> Tuple[np.ndarray, str]:
        wp, mode = self._active_waypoint(robot_xy, robot_z)
        if mode == "GOAL_REACHED":
            self.last_path_world = []
            self.last_lookahead_world = (float(wp[0]), float(wp[1]))
            return np.zeros(3, dtype=np.float32), mode

        G = elev_map.grid_size
        c = elev_map.half
        obs = elev_map.cls_map == elev_map.CELL_OBSTACLE

        # Hard obstacle inflation (2 cells = 0.30 m radius) + soft margin (3 cells = 0.45 m)
        hard = np.zeros_like(obs)
        soft = np.zeros_like(obs)
        obs_pts = np.argwhere(obs)
        if obs_pts.shape[0] > 0:
            gy_g, gx_g = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
            for ox, oy in obs_pts:
                d2 = (gy_g - ox) ** 2 + (gx_g - oy) ** 2
                hard |= d2 <= 4   # 2 cells (0.30 m)
                soft |= d2 <= 9   # 3 cells (0.45 m)
        # Never trap robot start cell inside hard wall
        hard[max(0, c - 1) : c + 2, max(0, c - 1) : c + 2] = False

        # Local target inside [1..G-2, 1..G-2] pointing toward active waypoint
        delta = wp - robot_xy
        dist_wp = float(np.linalg.norm(delta))
        if dist_wp > 2.2:
            local_wp = robot_xy + (delta / dist_wp) * 2.2
        else:
            local_wp = wp
        tx, ty = elev_map.world_to_grid(float(local_wp[0]), float(local_wp[1]))
        tx = int(np.clip(tx, 1, G - 2))
        ty = int(np.clip(ty, 1, G - 2))

        if hard[tx, ty]:
            # Snap local goal to nearest non-blocked cell toward robot
            free_pts = np.argwhere(~hard)
            if free_pts.shape[0] > 0:
                dists = np.sum((free_pts - np.array([tx, ty])) ** 2, axis=1)
                best = free_pts[int(np.argmin(dists))]
                tx, ty = int(best[0]), int(best[1])

        # 8-connected Dijkstra on 35x35 grid (prefer flat hallways over cutting across stairs)
        cost_grid = np.ones((G, G), dtype=np.float32)
        cost_grid[elev_map.cls_map == elev_map.CELL_STAIR] = 3.0
        cost_grid[elev_map.cls_map == elev_map.CELL_UNKNOWN] = 2.5
        cost_grid[soft] += 8.0

        dist_map = np.full((G, G), np.inf, dtype=np.float32)
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        dist_map[c, c] = 0.0
        pq: List[Tuple[float, int, int]] = [(0.0, c, c)]
        neighbors = (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, 1.414),
            (-1, 1, 1.414),
            (1, -1, 1.414),
            (1, 1, 1.414),
        )
        found = False
        while pq:
            cur_d, cx, cy = heapq.heappop(pq)
            if cx == tx and cy == ty:
                found = True
                break
            if cur_d > dist_map[cx, cy]:
                continue
            for dx, dy, step_len in neighbors:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < G and 0 <= ny < G and not hard[nx, ny]:
                    nd = cur_d + step_len * float(cost_grid[nx, ny])
                    if nd < dist_map[nx, ny]:
                        dist_map[nx, ny] = nd
                        parent[(nx, ny)] = (cx, cy)
                        heapq.heappush(pq, (nd, nx, ny))

        path_cells: List[Tuple[int, int]] = []
        if found:
            cur = (tx, ty)
            while cur in parent:
                path_cells.append(cur)
                cur = parent[cur]
            path_cells.append((c, c))
            path_cells.reverse()
        else:
            path_cells = [(c, c), (tx, ty)]

        self.last_path_world = [elev_map.grid_to_world(px, py) for px, py in path_cells]
        look_idx = min(len(self.last_path_world) - 1, 5)
        lx, ly = self.last_path_world[look_idx]
        self.last_lookahead_world = (lx, ly)

        vec = np.array([lx - float(robot_xy[0]), ly - float(robot_xy[1])], dtype=np.float32)
        vnorm = float(np.linalg.norm(vec))
        if vnorm < 1e-4:
            return np.zeros(3, dtype=np.float32), mode

        desired_yaw = float(np.arctan2(vec[1], vec[0]))
        yaw_err = wrap_pi(desired_yaw - robot_yaw)

        # Rotate desired direction into robot body frame
        cy_r, sy_r = np.cos(-robot_yaw), np.sin(-robot_yaw)
        dir_x_b = (cy_r * vec[0] - sy_r * vec[1]) / vnorm
        dir_y_b = (sy_r * vec[0] + cy_r * vec[1]) / vnorm

        if mode == "CLIMB_STAIRS":
            y_center = 5.5 if self.staircase == "north" else 0.0
            stair_x0 = 3.2 if self.staircase == "north" else 3.8
            y_err = y_center - float(robot_xy[1])
            ye = wrap_pi(0.0 - robot_yaw)
            if float(robot_xy[0]) < stair_x0 and abs(ye) > 0.28:
                vx = 0.22
                vy = float(np.clip(0.5 * y_err, -0.20, 0.20))
                wz = float(np.clip(1.6 * ye, -0.80, 0.80))
            else:
                vx = 0.65
                vy = float(np.clip(0.7 * y_err, -0.22, 0.22))
                wz = float(np.clip(1.0 * ye, -0.35, 0.35))
        else:
            turn_scale = max(0.15, float(np.cos(yaw_err)))
            base_speed = min(0.70, max(0.30, 0.70 * dist_wp))
            vx = float(np.clip(base_speed * turn_scale * dir_x_b, -0.25, 0.72))
            vy = float(np.clip(0.35 * dir_y_b, -0.30, 0.30))
            wz = float(np.clip(1.5 * yaw_err, -0.8, 0.8))

        return np.array([vx, vy, wz], dtype=np.float32), mode


def update_viewer_overlays(
    viewer: mujoco.viewer.Handle,
    elev_map: RollingElevationMap,
    nav: TraversabilityNavigator,
    robot_xy: np.ndarray,
    robot_z: float,
) -> None:
    """Draw RED obstacles, ORANGE stairs, GREEN goal beacon, YELLOW steering arrow."""
    scn = viewer.user_scn
    scn.ngeom = 0
    identity_mat = np.eye(3, dtype=np.float64).reshape(-1)

    def add_sphere(pos: np.ndarray, radius: float, rgba: np.ndarray) -> None:
        if scn.ngeom >= scn.maxgeom - 2:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            pos.astype(np.float64),
            identity_mat,
            rgba.astype(np.float32),
        )
        scn.ngeom += 1

    # 1. Active goal beacon (GREEN)
    goal_z = 1.60 if nav.wp_idx == 2 else 0.75
    add_sphere(
        np.array([nav.final_goal[0], nav.final_goal[1], goal_z], dtype=np.float64),
        0.16,
        np.array([0.1, 0.95, 0.25, 0.90], dtype=np.float32),
    )

    # 2. YELLOW steering arrow from robot base toward active Dijkstra lookahead
    if nav.last_lookahead_world is not None and scn.ngeom < scn.maxgeom - 2:
        lx, ly = nav.last_lookahead_world
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            identity_mat,
            np.array([1.0, 0.90, 0.08, 0.92], dtype=np.float32),
        )
        from_pt = np.array([robot_xy[0], robot_xy[1], robot_z + 0.28], dtype=np.float64)
        to_pt = np.array([lx, ly, robot_z + 0.28], dtype=np.float64)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.04, from_pt, to_pt)
        scn.ngeom += 1

    # 3. Subsampled ORANGE stair cells & RED obstacle cells closest to robot (keep < maxgeom)
    stair_pts = np.argwhere(elev_map.cls_map == elev_map.CELL_STAIR)
    if stair_pts.shape[0] > 0:
        d2 = np.sum((stair_pts - elev_map.half) ** 2, axis=1)
        order = np.argsort(d2)[:24]
        for idx in order:
            gx, gy = int(stair_pts[idx, 0]), int(stair_pts[idx, 1])
            wx, wy = elev_map.grid_to_world(gx, gy)
            add_sphere(
                np.array([wx, wy, float(elev_map.z_map[gx, gy]) + 0.04], dtype=np.float64),
                0.045,
                np.array([1.0, 0.55, 0.05, 0.85], dtype=np.float32),
            )

    obs_pts = np.argwhere(elev_map.cls_map == elev_map.CELL_OBSTACLE)
    if obs_pts.shape[0] > 0:
        d2 = np.sum((obs_pts - elev_map.half) ** 2, axis=1)
        order = np.argsort(d2)[:45]
        for idx in order:
            gx, gy = int(obs_pts[idx, 0]), int(obs_pts[idx, 1])
            wx, wy = elev_map.grid_to_world(gx, gy)
            add_sphere(
                np.array([wx, wy, min(float(elev_map.z_map[gx, gy]), robot_z + 0.35)], dtype=np.float64),
                0.055,
                np.array([1.0, 0.14, 0.14, 0.82], dtype=np.float32),
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live CPU ONNX demo: ANYmal-C obstacle avoidance + stair climbing"
    )
    parser.add_argument(
        "--onnx-dir",
        type=str,
        default="morpho_v2/exported",
        help="Directory containing policy.onnx and policy_meta.json",
    )
    parser.add_argument(
        "--xml",
        type=str,
        default="morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml",
        help="Apartment MuJoCo XML scene",
    )
    parser.add_argument(
        "--goal-object",
        type=str,
        default="backpack",
        choices=list(UPSTAIRS_OBJECTS.keys()),
        help="Upstairs target object to navigate to",
    )
    parser.add_argument(
        "--goal-xy",
        type=str,
        default=None,
        help="Optional explicit upstairs target 'x,y' overriding --goal-object",
    )
    parser.add_argument(
        "--staircase",
        type=str,
        default="main",
        choices=["main", "north"],
        help="Which 2nd-floor staircase to climb ('main' straight or 'north' mid-landing)",
    )
    args = parser.parse_args()

    onnx_path = os.path.join(args.onnx_dir, "policy.onnx")
    meta_path = os.path.join(args.onnx_dir, "policy_meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    env_cfg = meta["env_cfg"]
    model_cfg = meta["model_cfg"]
    graph = StaticGraphSpec.from_dict(meta["anymal_graph"])
    q_nom = np.asarray(meta["q_nom"], dtype=np.float32)

    decimation = int(env_cfg["decimation"])
    action_scale = float(env_cfg["action_scale"])
    action_clip = float(env_cfg["action_clip"])
    action_filter_alpha = float(env_cfg["action_filter_alpha"])
    history_len = int(model_cfg["history_len"])
    terrain_dim = int(model_cfg["terrain_dim"])

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    # Spawn in downstairs west wing facing +X clear of pillar, counter, and inverted pit
    d.qpos[0] = -8.0
    d.qpos[1] = 0.0
    d.qpos[2] = 0.56
    d.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d.ctrl[:] = q_nom
    mujoco.mj_forward(m, d)

    lidar_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar_site")
    assert lidar_site_id >= 0, "lidar_site missing from XML"

    control_dt = float(m.opt.timestep) * decimation
    scan_offsets_local = np.asarray(build_scan_offsets(), dtype=np.float32)
    lidar_ray_dirs = build_lidar_ray_dirs()

    elev_map = RollingElevationMap(grid_size=35, resolution=0.15)
    if args.goal_xy is not None:
        gx_s, gy_s = args.goal_xy.split(",")
        goal_xy = (float(gx_s), float(gy_s))
    else:
        goal_xy = UPSTAIRS_OBJECTS[args.goal_object]
    nav = TraversabilityNavigator(goal_xy=goal_xy, staircase=args.staircase)

    def build_frame(last_act: np.ndarray) -> np.ndarray:
        q = d.qpos[3:7]
        g_b = quat_rotate_inv_np(q, np.array([0.0, 0.0, -1.0], dtype=np.float32))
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
        return np.clip(frame, -20.0, 20.0)

    last_action = np.zeros(graph.num_joints, dtype=np.float32)
    init_frame = build_frame(last_action)
    history = np.repeat(init_frame[None, :], history_len, axis=0)

    # Initial 10 Hz LiDAR sweep before opening viewer
    elev_map.update_from_lidar(
        m, d, lidar_site_id, d.qpos[0:2], float(d.qpos[2]), lidar_ray_dirs
    )

    print(
        f"Loaded CPU ONNX policy -> {onnx_path} (trained {meta.get('total_steps_trained', 0):,} steps)"
    )
    print(
        f"Mission: downstairs (-8.0, 0.0) -> climb {args.staircase} stairs -> goal {goal_xy}"
    )
    print("Legend: RED=Obstacle | ORANGE=Stair | GREEN=Goal | YELLOW=Steering. Close viewer to exit.")

    with mujoco.viewer.launch_passive(m, d) as viewer:
        sim_t = 0.0
        step_idx = 0
        last_log_t = -1.0

        while viewer.is_running():
            loop_start = time.perf_counter()
            robot_xy = d.qpos[0:2].astype(np.float32)
            robot_z = float(d.qpos[2])
            robot_yaw = quat_to_yaw_np(d.qpos[3:7])

            # 10 Hz 3D LiDAR + RollingElevationMap update + Dijkstra replanning (every 5 policy ticks)
            if step_idx % 5 == 0:
                elev_map.update_from_lidar(
                    m, d, lidar_site_id, robot_xy, robot_z, lidar_ray_dirs
                )
                with viewer.lock():
                    update_viewer_overlays(viewer, elev_map, nav, robot_xy, robot_z)

            cmd, nav_mode = nav.compute_command(elev_map, robot_xy, robot_z, robot_yaw)
            scan_63 = elev_map.extract_heightscan_63(
                robot_xy, robot_z, robot_yaw, scan_offsets_local
            )

            frame = build_frame(last_action)
            history = np.concatenate([frame[None, :], history[:-1]], axis=0)
            obs_flat = np.concatenate([history.reshape(-1), cmd, scan_63], axis=0)
            ort_inputs = build_onnx_inputs_from_obs(obs_flat, graph, history_len, terrain_dim)

            t_inf0 = time.perf_counter()
            raw_action = sess.run(["action_mean"], ort_inputs)[0]
            ort_ms = (time.perf_counter() - t_inf0) * 1000.0

            raw_clipped = np.clip(raw_action, -action_clip, action_clip).astype(np.float32)
            action = (
                action_filter_alpha * raw_clipped
                + (1.0 - action_filter_alpha) * last_action
            )
            d.ctrl[:] = q_nom + action_scale * action
            last_action = action

            for _ in range(decimation):
                mujoco.mj_step(m, d)
            sim_t += control_dt
            step_idx += 1
            viewer.sync()

            if sim_t - last_log_t >= 1.0:
                last_log_t = sim_t
                vel_b = quat_rotate_inv_np(d.qpos[3:7], d.qvel[0:3])
                n_obs = int(np.sum(elev_map.cls_map == elev_map.CELL_OBSTACLE))
                n_stair = int(np.sum(elev_map.cls_map == elev_map.CELL_STAIR))
                print(
                    f"t={sim_t:5.1f}s [{nav_mode:<16}] | pos=({robot_xy[0]:+5.2f},{robot_xy[1]:+5.2f},{robot_z:4.2f}m) "
                    f"| obs={n_obs:3d} stair={n_stair:2d} | cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}) "
                    f"| act=({vel_b[0]:+.2f},{vel_b[1]:+.2f},{d.qvel[5]:+.2f}) | ort={ort_ms:.2f}ms"
                )

            rem = control_dt - (time.perf_counter() - loop_start)
            if rem > 0.0:
                time.sleep(rem)


if __name__ == "__main__":
    main()
