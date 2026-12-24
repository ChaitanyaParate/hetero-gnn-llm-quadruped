"""Generate the ROSpug Stage 2B navigation arena scaled x2.2 for ANYmal-C (6-tile 48m x 32m quilt).

Mirrors ROSpug's 5 sub-terrains (industrial_warehouse, narrow_hallway_arena,
three_sided_trap_arena, repeated_boxes, repeated_pillars) scaled x2.2 from ROSpug's
0.24 m width to ANYmal-C's 0.52 m width, plus a 6th stairs_and_warehouse tile to
retain 2-story 8-step stair climbing.

Run:
    python -m morpho_v2.scripts.build_hlc_nav_arena
"""

from __future__ import annotations

import os
from typing import List

OUT_XML = "morpho_v2/assets/anybotics_anymal_c/scene_hlc_nav_arena.xml"


def _box(name: str, cx: float, cy: float, cz: float, hx: float, hy: float, hz: float, mat: str, friction: str = "") -> str:
    fr = f' friction="{friction}"' if friction else ""
    return (
        f'    <geom name="{name}" type="box" '
        f'pos="{cx:.4f} {cy:.4f} {cz:.4f}" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
        f'group="0" material="{mat}"{fr}/>'
    )


def _cyl(name: str, cx: float, cy: float, cz: float, r: float, hz: float, mat: str) -> str:
    return (
        f'    <geom name="{name}" type="cylinder" '
        f'pos="{cx:.4f} {cy:.4f} {cz:.4f}" size="{r:.4f} {hz:.4f}" '
        f'group="0" material="{mat}" friction="0.8 0.02 0.01"/>'
    )


def _u_trap(
    prefix: str,
    cx: float,
    cy: float,
    width: float,
    depth: float,
    wall_h: float,
    wall_t: float,
    open_dir: str,
    mat: str,
    z_base: float = 0.0,
) -> List[str]:
    """Axis-aligned 3-sided U-trap (open_dir in {'+x', '-x', '+y', '-y'})."""
    hz = 0.5 * wall_h
    cz = z_base + hz
    hw = 0.5 * width
    hd = 0.5 * depth
    ht = 0.5 * wall_t
    if open_dir == "-x":  # back at +hd
        return [
            _box(f"{prefix}_back", cx + hd, cy, cz, ht, hw, hz, mat),
            _box(f"{prefix}_n", cx, cy + hw - ht, cz, hd, ht, hz, mat),
            _box(f"{prefix}_s", cx, cy - hw + ht, cz, hd, ht, hz, mat),
        ]
    if open_dir == "+x":  # back at -hd
        return [
            _box(f"{prefix}_back", cx - hd, cy, cz, ht, hw, hz, mat),
            _box(f"{prefix}_n", cx, cy + hw - ht, cz, hd, ht, hz, mat),
            _box(f"{prefix}_s", cx, cy - hw + ht, cz, hd, ht, hz, mat),
        ]
    if open_dir == "-y":  # back at +hd
        return [
            _box(f"{prefix}_back", cx, cy + hd, cz, hw, ht, hz, mat),
            _box(f"{prefix}_e", cx + hw - ht, cy, cz, ht, hd, hz, mat),
            _box(f"{prefix}_w", cx - hw + ht, cy, cz, ht, hd, hz, mat),
        ]
    if open_dir == "+y":  # back at -hd
        return [
            _box(f"{prefix}_back", cx, cy - hd, cz, hw, ht, hz, mat),
            _box(f"{prefix}_e", cx + hw - ht, cy, cz, ht, hd, hz, mat),
            _box(f"{prefix}_w", cx - hw + ht, cy, cz, ht, hd, hz, mat),
        ]
    raise ValueError(f"Unsupported open_dir: {open_dir}")


def build_xml() -> str:
    lines: List[str] = [
        '<mujoco model="anymal_c hlc_nav_6tile_arena">',
        '  <include file="anymal_c_v2.xml"/>',
        "",
        "  <visual>",
        '    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>',
        '    <rgba haze="0.15 0.22 0.30 1"/>',
        '    <global azimuth="135" elevation="-35" offwidth="640" offheight="480"/>',
        "  </visual>",
        "",
        "  <asset>",
        '    <texture type="skybox" builtin="gradient" rgb1="0.35 0.55 0.78" rgb2="0.06 0.09 0.14"',
        '      width="512" height="3072"/>',
        '    <texture type="2d" name="groundplane" builtin="checker" mark="edge"',
        '      rgb1="0.24 0.27 0.31" rgb2="0.18 0.20 0.24" markrgb="0.50 0.54 0.58"',
        '      width="300" height="300"/>',
        '    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="24 16" reflectance="0.10"/>',
        '    <material name="wall_mat" rgba="0.72 0.70 0.65 1" roughness="0.8"/>',
        '    <material name="hall_mat" rgba="0.35 0.55 0.75 1" roughness="0.7"/>',
        '    <material name="trap_mat" rgba="0.72 0.28 0.24 1" roughness="0.7"/>',
        '    <material name="cardbox_mat" rgba="0.66 0.50 0.30 1" roughness="0.8"/>',
        '    <material name="crate_mat" rgba="0.48 0.34 0.20 1" roughness="0.75"/>',
        '    <material name="fence_mat" rgba="0.92 0.72 0.14 1" roughness="0.5"/>',
        '    <material name="box_mat" rgba="0.62 0.36 0.58 1" roughness="0.7"/>',
        '    <material name="pillar_mat" rgba="0.26 0.62 0.52 1" roughness="0.6"/>',
        '    <material name="stair_mat" rgba="0.46 0.44 0.40 1" roughness="0.7"/>',
        '    <material name="step_mat" rgba="0.42 0.48 0.52 1" roughness="0.72"/>',
        '    <material name="terrace_mat" rgba="0.38 0.42 0.46 1" roughness="0.70"/>',
        '    <material name="upstairs_floor_mat" rgba="0.34 0.30 0.26 1" roughness="0.65"/>',
        "  </asset>",
        "",
        "  <worldbody>",
        '    <light pos="-10 0 12.0" dir="0 0 -1" directional="true"/>',
        '    <light pos="10 0 12.0" dir="0 0 -1" diffuse="0.55 0.55 0.55" directional="false"/>',
        "",
        "    <!-- Ground plane (48 m x 32 m 6-tile arena, group=0 for LiDAR) -->",
        '    <geom name="floor_ground" type="plane" size="0 0 0.05" group="0"',
        '      material="groundplane" friction="0.9 0.02 0.01"/>',
        "",
        "    <!-- ================================================================== -->",
        "    <!-- OUTER PERIMETER & 6-TILE DIVIDER WALLS (7 boxes, 16m x 16m tiles)  -->",
        "    <!-- ================================================================== -->",
        _box("wall_outer_w", -24.12, 0.0, 0.65, 0.12, 16.24, 0.65, "wall_mat"),
        _box("wall_outer_e", +24.12, 0.0, 0.65, 0.12, 16.24, 0.65, "wall_mat"),
        _box("wall_outer_s", 0.0, -16.12, 0.65, 24.24, 0.12, 0.65, "wall_mat"),
        _box("wall_outer_n", 0.0, +16.12, 0.65, 24.24, 0.12, 0.65, "wall_mat"),
        _box("wall_div_x1", -8.0, 0.0, 0.65, 0.12, 16.0, 0.65, "wall_mat"),
        _box("wall_div_x2", +8.0, 0.0, 0.65, 0.12, 16.0, 0.65, "wall_mat"),
        _box("wall_div_y0", 0.0, 0.0, 0.65, 24.0, 0.12, 0.65, "wall_mat"),
        "",
        "    <!-- ================================================================== -->",
        "    <!-- TILE (0,0) industrial_warehouse: x in [-24,-8], y in [-16,0]       -->",
        "    <!--   Stepped central loading dock (0.10/0.20m) + 10cm aisle curbs     -->",
        "    <!-- ================================================================== -->",
        _box("step_wh_0", -16.0, -8.0, 0.05, 2.60, 2.40, 0.05, "step_mat", "0.9 0.02 0.01"),
        _box("floor_deck_wh", -16.0, -8.0, 0.10, 2.20, 2.00, 0.10, "terrace_mat", "0.9 0.02 0.01"),
        _box("step_wh_n", -16.0, -3.0, 0.05, 7.20, 0.85, 0.05, "step_mat", "0.9 0.02 0.01"),
        _box("step_wh_s", -16.0, -13.0, 0.05, 7.20, 0.85, 0.05, "step_mat", "0.9 0.02 0.01"),
    ]
    lines.extend(_u_trap("obs_wh_ut1", -20.4, -8.0, width=2.40, depth=2.20, wall_h=1.20, wall_t=0.26, open_dir="+x", mat="trap_mat"))
    lines.extend(_u_trap("obs_wh_ut2", -11.6, -8.0, width=2.40, depth=2.20, wall_h=1.20, wall_t=0.26, open_dir="-x", mat="trap_mat"))
    wh_boxes = [
        ("obs_wh_b1", -19.8, -3.2, 0.60, 0.55, 0.48, 0.50, "cardbox_mat"),
        ("obs_wh_b2", -16.2, -2.8, 0.65, 0.65, 0.50, 0.55, "crate_mat"),
        ("obs_wh_b3", -12.6, -3.0, 0.55, 0.48, 0.48, 0.45, "cardbox_mat"),
        ("obs_wh_b4", -20.2, -12.8, 0.65, 0.58, 0.50, 0.55, "crate_mat"),
        ("obs_wh_b5", -16.0, -13.1, 0.58, 0.62, 0.46, 0.48, "cardbox_mat"),
        ("obs_wh_b6", -12.2, -12.6, 0.60, 0.50, 0.55, 0.50, "cardbox_mat"),
        ("obs_wh_b7", -18.5, -5.2, 0.45, 0.45, 0.45, 0.45, "cardbox_mat"),
        ("obs_wh_b8", -13.4, -10.8, 0.55, 0.52, 0.48, 0.55, "crate_mat"),
        ("obs_wh_fence1", -16.0, -5.2, 0.55, 1.30, 0.11, 0.55, "fence_mat"),
        ("obs_wh_fence2", -16.0, -10.8, 0.55, 1.30, 0.11, 0.55, "fence_mat"),
    ]
    for nm, cx, cy, cz, hx, hy, hz, mat in wh_boxes:
        lines.append(_box(nm, cx, cy, cz, hx, hy, hz, mat, "0.8 0.02 0.01"))

    lines.extend([
        "",
        "    <!-- ================================================================== -->",
        "    <!-- TILE (1,0) narrow_hallway_arena: x in [-8,+8], y in [-16,0]        -->",
        "    <!--   L-hallway w=1.50m w/ 3-step bridge, parallel w=1.32m & w=1.30m   -->",
        "    <!-- ================================================================== -->",
        _box("wall_hall_l1_s", 0.13, -11.17, 0.625, 5.13, 0.13, 0.625, "hall_mat"),
        _box("wall_hall_l1_n", -0.75, -9.41, 0.625, 4.25, 0.13, 0.625, "hall_mat"),
        _box("wall_hall_l2_e", 5.13, -7.80, 0.625, 0.13, 3.30, 0.625, "hall_mat"),
        _box("wall_hall_l2_w", 3.37, -7.02, 0.625, 0.13, 2.52, 0.625, "hall_mat"),
        # In-hallway 3-step up -> landing -> 2-step down staircase inside Leg-1
        _box("step_hall_u0", -2.45, -10.29, 0.05, 0.175, 0.75, 0.05, "stair_mat", "0.9 0.02 0.01"),
        _box("step_hall_u1", -2.10, -10.29, 0.10, 0.175, 0.75, 0.10, "stair_mat", "0.9 0.02 0.01"),
        _box("step_hall_u2", -1.75, -10.29, 0.15, 0.175, 0.75, 0.15, "stair_mat", "0.9 0.02 0.01"),
        _box("floor_deck_hall", -0.95, -10.29, 0.15, 0.625, 0.75, 0.15, "terrace_mat", "0.9 0.02 0.01"),
        _box("step_hall_d0", -0.15, -10.29, 0.10, 0.175, 0.75, 0.10, "stair_mat", "0.9 0.02 0.01"),
        _box("step_hall_d1", 0.20, -10.29, 0.05, 0.175, 0.75, 0.05, "stair_mat", "0.9 0.02 0.01"),
        # Parallel 1.32m corridor w/ 2-step threshold bridge
        _box("wall_hall_s1", -2.20, -6.28, 0.625, 2.70, 0.13, 0.625, "hall_mat"),
        _box("wall_hall_s2", -2.20, -4.70, 0.625, 2.70, 0.13, 0.625, "hall_mat"),
        _box("step_hall_s_u0", -2.80, -5.49, 0.05, 0.20, 0.66, 0.05, "stair_mat", "0.9 0.02 0.01"),
        _box("floor_deck_hall_s", -2.20, -5.49, 0.10, 0.40, 0.66, 0.10, "terrace_mat", "0.9 0.02 0.01"),
        _box("step_hall_s_d0", -1.60, -5.49, 0.05, 0.20, 0.66, 0.05, "stair_mat", "0.9 0.02 0.01"),
        # Third 1.30m corridor w/ raised 10cm stepped threshold pad
        _box("wall_hall_t1", 0.00, -3.27, 0.625, 2.25, 0.13, 0.625, "hall_mat"),
        _box("wall_hall_t2", 0.00, -1.71, 0.625, 2.25, 0.13, 0.625, "hall_mat"),
        _box("step_hall_t_pad", 0.00, -2.49, 0.05, 1.10, 0.65, 0.05, "step_mat", "0.9 0.02 0.01"),
        "",
        "    <!-- ================================================================== -->",
        "    <!-- TILE (2,0) three_sided_trap_arena: x in [+8,+24], y in [-16,0]     -->",
        "    <!--   3-tier concentric stepped plaza under primary central U-trap     -->",
        "    <!-- ================================================================== -->",
        _box("step_tr_0", 16.0, -8.0, 0.04, 3.60, 3.60, 0.04, "step_mat", "0.9 0.02 0.01"),
        _box("step_tr_1", 16.0, -8.0, 0.08, 3.20, 3.20, 0.08, "step_mat", "0.9 0.02 0.01"),
        _box("floor_deck_tr", 16.0, -8.0, 0.12, 2.80, 2.80, 0.12, "terrace_mat", "0.9 0.02 0.01"),
    ])
    lines.extend(_u_trap("obs_tr_main", +16.0, -8.0, width=2.40, depth=2.40, wall_h=1.25, wall_t=0.26, open_dir="-x", mat="trap_mat", z_base=0.24))
    lines.extend(_u_trap("obs_tr_n", +16.0, -3.0, width=2.30, depth=2.10, wall_h=1.20, wall_t=0.26, open_dir="-y", mat="trap_mat"))
    lines.extend(_u_trap("obs_tr_s", +16.0, -13.0, width=2.30, depth=2.10, wall_h=1.20, wall_t=0.26, open_dir="+y", mat="trap_mat"))
    lines.extend(_u_trap("obs_tr_e", +21.0, -8.0, width=2.30, depth=2.10, wall_h=1.20, wall_t=0.26, open_dir="-x", mat="trap_mat"))

    lines.extend([
        "",
        "    <!-- ================================================================== -->",
        "    <!-- TILE (0,1) repeated_boxes: x in [-24,-8], y in [0,+16]             -->",
        "    <!--   Multi-level stepped west/east terraces + central 10cm curb pad   -->",
        "    <!-- ================================================================== -->",
        _box("step_rb_w", -21.35, 8.0, 0.05, 2.65, 7.75, 0.05, "step_mat", "0.9 0.02 0.01"),
        _box("floor_deck_rb_w", -21.40, 8.0, 0.10, 2.40, 7.50, 0.10, "terrace_mat", "0.9 0.02 0.01"),
        _box("step_rb_e", -10.65, 8.0, 0.05, 2.65, 7.75, 0.05, "step_mat", "0.9 0.02 0.01"),
        _box("floor_deck_rb_e", -10.60, 8.0, 0.10, 2.40, 7.50, 0.10, "terrace_mat", "0.9 0.02 0.01"),
        _box("step_rb_mid", -16.0, 8.0, 0.05, 2.20, 3.20, 0.05, "step_mat", "0.9 0.02 0.01"),
    ])
    rep_boxes = [
        (-21.2, 13.0, 0.58, 0.48), (-17.6, 13.2, 0.62, 0.50), (-14.0, 12.8, 0.50, 0.55), (-10.6, 13.0, 0.56, 0.46),
        (-21.4, 9.6, 0.52, 0.54),  (-18.6, 9.8, 0.48, 0.48),  (-13.4, 9.4, 0.54, 0.46),  (-10.8, 9.2, 0.58, 0.50),
        (-21.0, 5.2, 0.56, 0.48),  (-17.8, 4.4, 0.64, 0.46),  (-14.2, 4.6, 0.50, 0.52),  (-10.8, 5.0, 0.55, 0.50),
    ]
    for idx, (cx, cy, hx, hy) in enumerate(rep_boxes):
        hz = 0.50 if idx % 2 == 0 else 0.60
        if cx <= -19.0 or cx >= -13.0:
            z_base = 0.20
        elif -18.2 <= cx <= -13.8 and 4.8 <= cy <= 11.2:
            z_base = 0.10
        else:
            z_base = 0.0
        lines.append(_box(f"obs_box_{idx}", cx, cy, z_base + hz, hx, hy, hz, "box_mat", "0.8 0.02 0.01"))

    lines.extend([
        "",
        "    <!-- ================================================================== -->",
        "    <!-- TILE (1,1) repeated_pillars: x in [-8,+8], y in [0,+16]            -->",
        "    <!--   Central 3-tier stepped pyramid + 4 corner 10cm stepping pads     -->",
        "    <!-- ================================================================== -->",
        _box("pyr_pil_0", 0.0, 8.0, 0.04, 3.00, 3.00, 0.04, "step_mat", "0.9 0.02 0.01"),
        _box("pyr_pil_1", 0.0, 8.0, 0.08, 2.50, 2.50, 0.08, "step_mat", "0.9 0.02 0.01"),
        _box("pyr_pil_2", 0.0, 8.0, 0.12, 2.00, 2.00, 0.12, "terrace_mat", "0.9 0.02 0.01"),
        _box("step_pil_nw", -4.2, 12.2, 0.05, 2.40, 2.20, 0.05, "step_mat", "0.9 0.02 0.01"),
        _box("step_pil_ne", 4.2, 12.2, 0.05, 2.40, 2.20, 0.05, "step_mat", "0.9 0.02 0.01"),
        _box("step_pil_sw", -4.2, 4.2, 0.05, 2.40, 2.20, 0.05, "step_mat", "0.9 0.02 0.01"),
        _box("step_pil_se", 4.2, 4.2, 0.05, 2.40, 2.20, 0.05, "step_mat", "0.9 0.02 0.01"),
    ])
    pillars = [
        (-5.6, 13.4, 0.42), (-2.2, 13.0, 0.46), (1.4, 13.4, 0.38), (5.0, 13.0, 0.44),
        (-5.2, 9.8, 0.40),  (-2.8, 10.2, 0.36), (2.8, 10.0, 0.42), (5.4, 9.6, 0.45),
        (-5.6, 6.2, 0.44),  (-2.6, 5.6, 0.40),  (2.6, 5.8, 0.38),  (5.4, 6.0, 0.42),
        (-3.6, 2.6, 0.46),  (3.6, 2.6, 0.44),
    ]
    for idx, (cx, cy, r) in enumerate(pillars):
        lines.append(_cyl(f"obs_pil_{idx}", cx, cy, 0.60, r, 0.60, "pillar_mat"))

    lines.extend([
        "",
        "    <!-- ================================================================== -->",
        "    <!-- TILE (2,1) stairs_and_warehouse: x in [+8,+24], y in [0,+16]       -->",
        "    <!-- ================================================================== -->",
        _box("wall_st_div_s", 15.0, 1.86, 1.35, 0.12, 1.74, 1.35, "wall_mat"),
        _box("wall_st_div_m", 15.0, 8.40, 1.35, 0.12, 2.00, 1.35, "wall_mat"),
        _box("wall_st_div_n", 15.0, 14.30, 1.35, 0.12, 1.70, 1.35, "wall_mat"),
        _box("wall_main_stair_l", 16.2, 6.52, 1.35, 1.25, 0.12, 1.35, "wall_mat"),
        _box("wall_main_stair_r", 16.2, 3.48, 1.35, 1.25, 0.12, 1.35, "wall_mat"),
        _box("wall_north_stair_s", 15.9, 10.28, 1.35, 1.55, 0.12, 1.35, "wall_mat"),
        _box("wall_north_stair_n", 15.9, 12.72, 1.35, 1.55, 0.12, 1.35, "wall_mat"),
    ])
    for k in range(8):
        hz = 0.07 * (k + 1)
        lines.append(_box(f"main_stair_{k}", 15.15 + 0.30 * k, 5.0, hz, 0.15, 1.40, hz, "stair_mat", "0.9 0.02 0.01"))
    for k in range(4):
        hz = 0.07 * (k + 1)
        lines.append(_box(f"north_stair_{k}", 14.55 + 0.30 * k, 11.5, hz, 0.15, 1.10, hz, "stair_mat", "0.9 0.02 0.01"))
    lines.append(_box("north_landing", 15.90, 11.5, 0.28, 0.30, 1.10, 0.28, "stair_mat", "0.9 0.02 0.01"))
    for k in range(4, 8):
        hz = 0.07 * (k + 1)
        lines.append(_box(f"north_stair_{k}", 16.35 + 0.30 * (k - 4), 11.5, hz, 0.15, 1.10, hz, "stair_mat", "0.9 0.02 0.01"))

    lines.append(_box("floor_upstairs", 20.64, 8.0, 1.04, 3.24, 7.88, 0.08, "upstairs_floor_mat", "0.9 0.02 0.01"))
    extra_st_obs = [
        ("obs_st_1", 11.2, 3.2, 0.50, 0.50, 0.50, 0.50, "cardbox_mat"),
        ("obs_st_2", 11.6, 8.4, 0.55, 0.55, 0.48, 0.55, "crate_mat"),
        ("obs_st_3", 10.8, 12.8, 0.50, 0.48, 0.52, 0.50, "cardbox_mat"),
        ("obs_up_1", 20.2, 4.0, 1.62, 0.48, 0.48, 0.50, "cardbox_mat"),
        ("obs_up_2", 20.8, 8.8, 1.62, 0.52, 0.52, 0.50, "crate_mat"),
        ("obs_up_3", 19.8, 13.0, 1.62, 0.46, 0.46, 0.50, "cardbox_mat"),
    ]
    for nm, cx, cy, cz, hx, hy, hz, mat in extra_st_obs:
        lines.append(_box(nm, cx, cy, cz, hx, hy, hz, mat, "0.8 0.02 0.01"))

    lines.extend([
        "  </worldbody>",
        "</mujoco>",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    os.makedirs(os.path.dirname(OUT_XML), exist_ok=True)
    xml = build_xml()
    with open(OUT_XML, "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"Wrote {OUT_XML} ({len(xml.splitlines())} lines)")


if __name__ == "__main__":
    main()
