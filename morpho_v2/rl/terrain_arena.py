"""Static 3x3 seamlessly connected box-stair quilt and 9x7 local 2.5D elevation scan.

Single source of truth shared across:
- MJCF arena generation (`scene_stairs_v2.xml`, 68 axis-aligned `<geom type="box" group="0"/>`)
- Fast pure-JAX analytic height queries & noisy 9x7 elevation scan in MJX
- Spawn-level terrain curriculum poses (Levels 0..6 across connected pyramids & pits)
- Day 12 ROS 2 C++ `elevation_map_cpp` scan grid geometry contract
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

DEFAULT_STAIRS_XML = "morpho_v2/assets/anybotics_anymal_c/scene_stairs_v2.xml"
NUM_TERRAIN_LEVELS = 7

# Yaw-aligned 9x7 forward-biased local elevation grid (matching Day 12 elevation_map_cpp)
SCAN_NX = 9
SCAN_NY = 7
SCAN_DX = 0.15
SCAN_DY = 0.15
SCAN_X_MIN = -0.45  # X in [-0.45, +0.75] m
SCAN_Y_MIN = -0.45  # Y in [-0.45, +0.45] m
SCAN_DIM = SCAN_NX * SCAN_NY  # 63
NOMINAL_BASE_Z = 0.53


@dataclass(frozen=True)
class BoxSpec:
    """Single static axis-aligned terrain box in world coordinates."""

    name: str
    cx: float
    cy: float
    cz: float
    hx: float
    hy: float
    hz: float
    material: str

    @property
    def z_top(self) -> float:
        return self.cz + self.hz


@dataclass(frozen=True)
class TerrainArenaSpec:
    """Precomputed geometry and scan grid arrays for the 3x3 connected stair quilt."""

    boxes: Tuple[BoxSpec, ...]
    tile_centers: np.ndarray      # (7, 2)
    box_centers_xy: np.ndarray    # (B, 2)
    box_half_xy: np.ndarray       # (B, 2)
    box_z_tops: np.ndarray        # (B,)
    scan_offsets_xy: np.ndarray   # (63, 2)

    def to_jax_arrays(
        self,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return arena tensors as JAX float32 arrays for jitted rollouts."""
        return (
            jnp.asarray(self.box_centers_xy, dtype=jnp.float32),
            jnp.asarray(self.box_half_xy, dtype=jnp.float32),
            jnp.asarray(self.box_z_tops, dtype=jnp.float32),
            jnp.asarray(self.scan_offsets_xy, dtype=jnp.float32),
            jnp.asarray(self.tile_centers, dtype=jnp.float32),
        )


def build_scan_offsets() -> np.ndarray:
    """Build row-major (9x7 -> 63, 2) local yaw-aligned scan sample offsets."""
    xs = SCAN_X_MIN + np.arange(SCAN_NX, dtype=np.float32) * SCAN_DX
    ys = SCAN_Y_MIN + np.arange(SCAN_NY, dtype=np.float32) * SCAN_DY
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1).astype(np.float32)


def build_default_arena() -> TerrainArenaSpec:
    """Construct the seamless 3x3 connected stair quilt (18m x 18m, 68 static boxes).

    Each tile is 6.0 m x 6.0 m (`+/-3.0 m`), touching edge-to-edge with zero gaps:
      y=+6: [Lvl 4: 12cm Pyramid (-6,+6)] [Lvl 5: 16cm Inv.Crater (0,+6)] [Lvl 2:  8cm Pyramid (+6,+6)]
      y= 0: [Lvl 1:  4cm Pyramid (-6, 0)] [Lvl 0: Flat Plaza       (0, 0)] [Lvl 3: 12cm Inv.Crater (+6, 0)]
      y=-6: [Filler: 10cm Pyramid(-6,-6)] [Lvl 6: 16cm Pyramid     (0,-6)] [Filler: 6cm Pyramid (+6,-6)]
    """
    tile_centers = np.array(
        [
            [0.0, 0.0],    # Level 0: Flat Plaza
            [-6.0, 0.0],   # Level 1: 4 cm Upright Pyramid
            [6.0, 6.0],    # Level 2: 8 cm Upright Pyramid
            [6.0, 0.0],    # Level 3: 12 cm Inverted Crater
            [-6.0, 6.0],   # Level 4: 12 cm Upright Pyramid
            [0.0, 6.0],    # Level 5: 16 cm Inverted Crater
            [0.0, -6.0],   # Level 6: 16 cm Upright Pyramid
        ],
        dtype=np.float32,
    )

    boxes = []

    # Curriculum upright pyramids (Levels 0, 1, 2, 4, 6): step0 reaches +/-3.00 m
    pyramid_defs = [
        ("lvl0", 0.0, 0.0, 0.03, 3, 2.40, "stair_3cm"),   # Gentle 3cm starter stair pad (z_top=0.09m)
        ("lvl1", -6.0, 0.0, 0.04, 5, 1.80, "stair_4cm"),
        ("lvl2", 6.0, 6.0, 0.08, 5, 1.80, "stair_8cm"),
        ("lvl4", -6.0, 6.0, 0.12, 5, 1.80, "stair_12cm"),
        ("lvl6", 0.0, -6.0, 0.16, 5, 1.80, "stair_16cm"),
        # Connected filler corner pyramids filling the 3x3 quilt seamlessly
        ("fill_10cm", -6.0, -6.0, 0.10, 4, 2.10, "stair_10cm"),
        ("fill_6cm", 6.0, -6.0, 0.06, 4, 2.10, "stair_6cm"),
    ]
    tread = 0.30
    for tag, cx, cy, rise, n_steps, top_half, mat in pyramid_defs:
        for k in range(n_steps):
            half = top_half + (n_steps - 1 - k) * tread
            hz = 0.5 * rise
            cz = (k + 0.5) * rise
            boxes.append(
                BoxSpec(
                    name=f"{tag}_step{k}",
                    cx=cx,
                    cy=cy,
                    cz=cz,
                    hx=half,
                    hy=half,
                    hz=hz,
                    material=mat,
                )
            )

    # Levels 3 & 5: 5-ring Inverted Stair Craters (20 disjoint boxes each)
    # Ascends 3 steps from +/-1.10m center pit to a +/-2.36m crest, then descends to meet +/-3.00m edges.
    crater_defs = [
        (3, 6.0, 0.0, 0.12, "pit_12cm"),
        (5, 0.0, 6.0, 0.16, "pit_16cm"),
    ]
    pit_rings = [
        (1.10, 1.42, 1),
        (1.42, 1.74, 2),
        (1.74, 2.36, 3),
        (2.36, 2.68, 2),
        (2.68, 3.00, 1),
    ]
    for level_idx, cx, cy, rise, mat in crater_defs:
        for k, (r_in, r_out, lvl_mult) in enumerate(pit_rings):
            z_top = lvl_mult * rise
            cz = 0.5 * z_top
            hz = 0.5 * z_top
            w = r_out - r_in
            mid = 0.5 * (r_in + r_out)
            boxes.extend(
                [
                    BoxSpec(f"lvl{level_idx}_r{k}_e", cx + mid, cy, cz, 0.5 * w, r_out, hz, mat),
                    BoxSpec(f"lvl{level_idx}_r{k}_w", cx - mid, cy, cz, 0.5 * w, r_out, hz, mat),
                    BoxSpec(f"lvl{level_idx}_r{k}_n", cx, cy + mid, cz, r_in, 0.5 * w, hz, mat),
                    BoxSpec(f"lvl{level_idx}_r{k}_s", cx, cy - mid, cz, r_in, 0.5 * w, hz, mat),
                ]
            )

    # 4 tall 1.60m perimeter walls enclosing [-9.0, +9.0] x [-9.0, +9.0] (never escape to flat ground)
    boxes.extend(
        [
            BoxSpec("wall_e", 9.20, 0.00, 0.80, 0.20, 9.40, 0.80, "arena_wall"),
            BoxSpec("wall_w", -9.20, 0.00, 0.80, 0.20, 9.40, 0.80, "arena_wall"),
            BoxSpec("wall_n", 0.00, 9.20, 0.80, 9.00, 0.20, 0.80, "arena_wall"),
            BoxSpec("wall_s", 0.00, -9.20, 0.80, 9.00, 0.20, 0.80, "arena_wall"),
        ]
    )

    box_centers_xy = np.array([[b.cx, b.cy] for b in boxes], dtype=np.float32)
    box_half_xy = np.array([[b.hx, b.hy] for b in boxes], dtype=np.float32)
    box_z_tops = np.array([b.z_top for b in boxes], dtype=np.float32)
    scan_offsets_xy = build_scan_offsets()

    return TerrainArenaSpec(
        boxes=tuple(boxes),
        tile_centers=tile_centers,
        box_centers_xy=box_centers_xy,
        box_half_xy=box_half_xy,
        box_z_tops=box_z_tops,
        scan_offsets_xy=scan_offsets_xy,
    )


def build_arena_xml_string(arena: TerrainArenaSpec) -> str:
    """Render the seamless 3x3 connected box-stair MuJoCo XML scene string."""
    geom_lines = []
    for b in arena.boxes:
        geom_lines.append(
            f'    <geom name="{b.name}" type="box" '
            f'pos="{b.cx:.4f} {b.cy:.4f} {b.cz:.4f}" '
            f'size="{b.hx:.4f} {b.hy:.4f} {b.hz:.4f}" '
            f'material="{b.material}" group="0" friction="0.8 0.02 0.01"/>'
        )
    geoms_block = "\n".join(geom_lines)

    return f"""<mujoco model="anymal_c_stairs_arena">
  <include file="anymal_c_v2.xml"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="130" elevation="-25"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.15"/>
    <material name="stair_3cm" rgba="0.38 0.56 0.44 1" specular="0.1" shininess="0.2"/>
    <material name="stair_4cm" rgba="0.32 0.62 0.45 1" specular="0.1" shininess="0.2"/>
    <material name="stair_6cm" rgba="0.28 0.60 0.62 1" specular="0.1" shininess="0.2"/>
    <material name="stair_8cm" rgba="0.28 0.52 0.72 1" specular="0.1" shininess="0.2"/>
    <material name="stair_10cm" rgba="0.56 0.56 0.36 1" specular="0.1" shininess="0.2"/>
    <material name="stair_12cm" rgba="0.78 0.54 0.24 1" specular="0.1" shininess="0.2"/>
    <material name="stair_16cm" rgba="0.72 0.28 0.28 1" specular="0.1" shininess="0.2"/>
    <material name="pit_12cm" rgba="0.85 0.65 0.20 1" specular="0.1" shininess="0.2"/>
    <material name="pit_16cm" rgba="0.80 0.25 0.45 1" specular="0.1" shininess="0.2"/>
    <material name="arena_wall" rgba="0.24 0.27 0.32 1" specular="0.1" shininess="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 16" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" group="0" friction="0.8 0.02 0.01"/>
{geoms_block}
  </worldbody>
</mujoco>
"""


def generate_arena_xml(output_path: str = DEFAULT_STAIRS_XML) -> str:
    """Write `scene_stairs_v2.xml` from `build_default_arena()` and return the path."""
    arena = build_default_arena()
    xml_str = build_arena_xml_string(arena)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_str)
    return output_path


def query_terrain_height(
    xy: jax.Array,
    box_centers_xy: jax.Array,
    box_half_xy: jax.Array,
    box_z_tops: jax.Array,
) -> jax.Array:
    """Analytic exact terrain Z height at arbitrary shape (..., 2) XY point(s)."""
    diff = jnp.abs(xy[..., None, :] - box_centers_xy)  # (..., B, 2)
    inside = (diff[..., 0] <= box_half_xy[:, 0] + 1.0e-4) & (
        diff[..., 1] <= box_half_xy[:, 1] + 1.0e-4
    )
    z_hits = jnp.where(inside, box_z_tops, 0.0)
    return jnp.maximum(0.0, jnp.max(z_hits, axis=-1))


def query_foot_terrain_height(
    foot_xy: jax.Array,
    box_centers_xy: jax.Array,
    box_half_xy: jax.Array,
    box_z_tops: jax.Array,
    radius: float = 0.025,
) -> jax.Array:
    """Query max terrain height under a 5-point cross stencil per foot (4, 2) -> (4,)."""
    stencil = jnp.array(
        [
            [0.0, 0.0],
            [radius, 0.0],
            [-radius, 0.0],
            [0.0, radius],
            [0.0, -radius],
        ],
        dtype=jnp.float32,
    )
    pts = foot_xy[:, None, :] + stencil[None, :, :]  # (4, 5, 2)
    heights = query_terrain_height(pts, box_centers_xy, box_half_xy, box_z_tops)
    return jnp.max(heights, axis=-1)


def compute_heightscan(
    base_pos: jax.Array,
    base_quat: jax.Array,
    scan_offsets_xy: jax.Array,
    box_centers_xy: jax.Array,
    box_half_xy: jax.Array,
    box_z_tops: jax.Array,
    xy_jitter: jax.Array | None = None,
) -> jax.Array:
    """Compute yaw-aligned 9x7 relative elevation scan (63,) around robot base.

    Convention (matching Day 12 `elevation_map_cpp`):
      `h_ij = clip((base_z - z_terrain(x_ij, y_ij)) - 0.53, -1.0, 1.0)`
    On flat ground at z=0.53 m, h_ij = 0.0; ahead of a 16 cm step up, h_ij = -0.16.
    """
    w, x, y, z = base_quat[0], base_quat[1], base_quat[2], base_quat[3]
    yaw = jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = jnp.cos(yaw), jnp.sin(yaw)

    ox = scan_offsets_xy[:, 0]
    oy = scan_offsets_xy[:, 1]
    world_xy = jnp.stack(
        [base_pos[0] + c * ox - s * oy, base_pos[1] + s * ox + c * oy],
        axis=-1,
    )
    if xy_jitter is not None:
        world_xy = world_xy + xy_jitter[None, :]

    z_terrain = query_terrain_height(world_xy, box_centers_xy, box_half_xy, box_z_tops)
    rel_h = (base_pos[2] - z_terrain) - NOMINAL_BASE_Z
    return jnp.clip(rel_h, -1.0, 1.0)


def add_lidar_noise(
    clean_scan: jax.Array,
    rng: jax.Array,
    z_bias: jax.Array,
    noise_scale: float = 1.0,
    cell_noise_std: float = 0.015,
    drop_prob: float = 0.08,
) -> jax.Array:
    """Inject realistic 3D LiDAR elevation noise, drift bias, and riser-shadow dropout."""
    if noise_scale <= 0.0:
        return clean_scan

    k_cell, k_drop = jax.random.split(rng, 2)
    cell_noise = jax.random.normal(k_cell, clean_scan.shape) * (cell_noise_std * noise_scale)
    noisy = clean_scan + cell_noise + z_bias * noise_scale

    effective_drop = drop_prob * jnp.minimum(jnp.float32(noise_scale), jnp.float32(1.0))
    drop_mask = jax.random.uniform(k_drop, clean_scan.shape) < effective_drop
    fill_val = jnp.mean(noisy)
    noisy = jnp.where(drop_mask, fill_val, noisy)
    return jnp.clip(noisy, -1.0, 1.0)


def sample_spawn_pose(
    rng: jax.Array,
    level: jax.Array,
    tile_centers: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Sample `(spawn_x, spawn_y, spawn_yaw)` on flat pads inside the connected quilt."""
    k_u, k_v, k_yaw = jax.random.split(rng, 3)
    center = tile_centers[jnp.clip(level, 0, NUM_TERRAIN_LEVELS - 1)]
    cx, cy = center[0], center[1]

    u = jax.random.uniform(k_u, (), minval=-1.0, maxval=1.0)
    v = jax.random.uniform(k_v, (), minval=-1.0, maxval=1.0)
    spawn_yaw = jax.random.uniform(k_yaw, (), minval=-jnp.pi, maxval=jnp.pi)

    is_flat = level == 0
    is_pit = (level == 3) | (level == 5)
    # Level 0 plaza: +/-1.5m | Inverted craters: +/-0.35m | Upright pyramid tops: +/-0.80m
    half_span = jnp.where(is_flat, 1.50, jnp.where(is_pit, 0.35, 0.80))
    spawn_x = cx + u * half_span
    spawn_y = cy + v * half_span
    return spawn_x, spawn_y, spawn_yaw


def build_arena_from_mj_model(
    mj_model: mujoco.MjModel,
    grid_step: float = 0.30,
    obs_clearance: float = 0.62,
) -> Tuple[TerrainArenaSpec, np.ndarray, np.ndarray, np.ndarray]:
    """Extract static world geometry from any MJCF and precompute stratified spawn banks."""
    boxes: list[BoxSpec] = []
    blockers: list[Tuple[float, float, float, float]] = []
    walkables: list[Tuple[float, float, float, float, float]] = []

    for g in range(mj_model.ngeom):
        if int(mj_model.geom_bodyid[g]) != 0 or int(mj_model.geom_group[g]) != 0:
            continue
        gtype = int(mj_model.geom_type[g])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue

        cx, cy, cz = (float(v) for v in mj_model.geom_pos[g])
        sx, sy, sz = (float(v) for v in mj_model.geom_size[g])
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            hx, hy, hz = sx, sy, sz
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            hx, hy, hz = sx, sx, sy
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            hx, hy, hz = sx, sx, sx
        else:
            continue

        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
        boxes.append(BoxSpec(name, cx, cy, cz, hx, hy, hz, "static"))
        if name.startswith(("wall_", "obs_", "obj_")):
            blockers.append((cx, cy, hx + obs_clearance, hy + obs_clearance))
        else:
            walkables.append((cx, cy, hx, hy, cz + hz))

    assert len(boxes) > 0, "Expected static boxes/obstacles in worldbody group=0"

    xs_lo = [b.cx - b.hx for b in boxes]
    xs_hi = [b.cx + b.hx for b in boxes]
    ys_lo = [b.cy - b.hy for b in boxes]
    ys_hi = [b.cy + b.hy for b in boxes]
    min_x, max_x = min(xs_lo) + 0.85, max(xs_hi) - 0.85
    min_y, max_y = min(ys_lo) + 0.85, max(ys_hi) - 0.85

    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    stencil = np.vstack(
        [
            np.zeros((1, 2), dtype=np.float32),
            0.45 * np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32),
        ]
    )

    if walkables:
        w_arr = np.asarray(walkables, dtype=np.float32)
        w_c = w_arr[:, :2]
        w_h = w_arr[:, 2:4]
        w_z = w_arr[:, 4]
    else:
        w_c = np.zeros((0, 2), dtype=np.float32)
        w_h = np.zeros((0, 2), dtype=np.float32)
        w_z = np.zeros((0,), dtype=np.float32)

    b_arr = np.asarray(blockers, dtype=np.float32) if blockers else np.zeros((0, 4), dtype=np.float32)

    def _walk_z(pts: np.ndarray) -> np.ndarray:
        if w_c.shape[0] == 0:
            return np.zeros((pts.shape[0],), dtype=np.float32)
        diff = np.abs(pts[:, None, :] - w_c[None, :, :])
        inside = (diff[..., 0] <= w_h[None, :, 0] + 1.0e-4) & (
            diff[..., 1] <= w_h[None, :, 1] + 1.0e-4
        )
        hits = np.where(inside, w_z[None, :], 0.0)
        return np.maximum(0.0, np.max(hits, axis=-1))

    wide_ring = np.vstack(
        [
            np.zeros((1, 2), dtype=np.float32),
            1.00 * np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32),
        ]
    )

    long_stair_boxes = [
        (b.cx, b.cy, b.hx, b.hy)
        for b in boxes
        if ("main_stair" in b.name) or ("north_stair" in b.name) or ("north_landing" in b.name)
    ]
    ls_arr = (
        np.asarray(long_stair_boxes, dtype=np.float32)
        if long_stair_boxes
        else np.zeros((0, 4), dtype=np.float32)
    )

    spawn_pts: list[list[float]] = []
    stair_pts: list[list[float]] = []
    long_stair_pts: list[list[float]] = []
    for x in np.arange(min_x, max_x + 1e-6, grid_step):
        for y in np.arange(min_y, max_y + 1e-6, grid_step):
            if b_arr.shape[0] > 0:
                if np.any(
                    (np.abs(x - b_arr[:, 0]) <= b_arr[:, 2])
                    & (np.abs(y - b_arr[:, 1]) <= b_arr[:, 3])
                ):
                    continue
            pts = np.array([x, y], dtype=np.float32)[None, :] + stencil
            zs = _walk_z(pts)
            if float(np.max(zs) - np.min(zs)) > 0.30:
                continue
            cell = [float(x), float(y), float(np.max(zs))]
            spawn_pts.append(cell)

            zs_wide = _walk_z(np.array([x, y], dtype=np.float32)[None, :] + wide_ring)
            if float(np.max(zs_wide) - np.min(zs_wide)) >= 0.08:
                stair_pts.append(cell)

            if ls_arr.shape[0] > 0:
                if np.any(
                    (np.abs(x - ls_arr[:, 0]) <= (ls_arr[:, 2] + 1.00))
                    & (np.abs(y - ls_arr[:, 1]) <= ls_arr[:, 3])
                ):
                    long_stair_pts.append(cell)

    assert len(spawn_pts) > 50, f"Too few valid spawn cells found: {len(spawn_pts)}"
    spawn_bank = np.asarray(spawn_pts, dtype=np.float32)
    stair_spawn_bank = (
        np.asarray(stair_pts, dtype=np.float32) if len(stair_pts) > 0 else spawn_bank
    )
    long_stair_bank = (
        np.asarray(long_stair_pts, dtype=np.float32)
        if len(long_stair_pts) > 0
        else stair_spawn_bank
    )

    arena = TerrainArenaSpec(
        boxes=tuple(boxes),
        tile_centers=np.zeros((NUM_TERRAIN_LEVELS, 2), dtype=np.float32),
        box_centers_xy=np.array([[b.cx, b.cy] for b in boxes], dtype=np.float32),
        box_half_xy=np.array([[b.hx, b.hy] for b in boxes], dtype=np.float32),
        box_z_tops=np.array([b.z_top for b in boxes], dtype=np.float32),
        scan_offsets_xy=build_scan_offsets(),
    )
    return arena, spawn_bank, stair_spawn_bank, long_stair_bank


def sample_random_spawn_from_bank(
    rng: jax.Array,
    spawn_bank: jax.Array,
    stair_spawn_bank: jax.Array,
    long_stair_bank: jax.Array,
    box_centers_xy: jax.Array,
    box_half_xy: jax.Array,
    box_z_tops: jax.Array,
    long_stair_prob: float = 0.35,
    stair_prob: float = 0.35,
    jitter: float = 0.10,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sample `(spawn_x, spawn_y, z_ground, spawn_yaw)` across 8-step stairs, other stairs & flats."""
    k_mode, k_all, k_st, k_ls, k_dx, k_dy, k_yaw, k_dir, k_dyaw = jax.random.split(rng, 9)
    u_mode = jax.random.uniform(k_mode, ())
    use_long = u_mode < long_stair_prob
    use_stair = (u_mode >= long_stair_prob) & (u_mode < (long_stair_prob + stair_prob))

    idx_all = jax.random.randint(k_all, (), 0, spawn_bank.shape[0], dtype=jnp.int32)
    idx_st = jax.random.randint(k_st, (), 0, stair_spawn_bank.shape[0], dtype=jnp.int32)
    idx_ls = jax.random.randint(k_ls, (), 0, long_stair_bank.shape[0], dtype=jnp.int32)

    base_xy = jnp.where(
        use_long,
        long_stair_bank[idx_ls, 0:2],
        jnp.where(use_stair, stair_spawn_bank[idx_st, 0:2], spawn_bank[idx_all, 0:2]),
    )
    dx = jax.random.uniform(k_dx, (), minval=-jitter, maxval=jitter)
    dy = jax.random.uniform(k_dy, (), minval=-jitter, maxval=jitter)
    spawn_x = base_xy[0] + dx
    spawn_y = base_xy[1] + dy

    full_yaw = jax.random.uniform(k_yaw, (), minval=-jnp.pi, maxval=jnp.pi)
    base_dir = jnp.where(jax.random.uniform(k_dir, ()) < 0.5, 0.0, jnp.pi)
    dyaw = jax.random.uniform(k_dyaw, (), minval=-0.61, maxval=0.61)
    long_yaw = jnp.arctan2(jnp.sin(base_dir + dyaw), jnp.cos(base_dir + dyaw))
    spawn_yaw = jnp.where(use_long, long_yaw, full_yaw)

    angles = jnp.linspace(0.0, 2.0 * jnp.pi, 8, endpoint=False)
    ring = 0.45 * jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    stencil = jnp.concatenate([jnp.zeros((1, 2), dtype=jnp.float32), ring], axis=0)
    pts_9 = jnp.array([spawn_x, spawn_y], dtype=jnp.float32)[None, :] + stencil
    z_ground = jnp.max(
        query_terrain_height(pts_9, box_centers_xy, box_half_xy, box_z_tops)
    )
    return spawn_x, spawn_y, z_ground, spawn_yaw
