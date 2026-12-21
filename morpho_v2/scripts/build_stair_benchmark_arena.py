"""Procedural generator for Morpho-V2's 3x3 Seamless Wall-to-Wall Stair Mega-Arena.

Packs all 9 open-source quadruped benchmark terrain tiles into a tight 18 m x 18 m
edge-to-edge quilt (`x, y in [-9.0, +9.0]`, 102 primitive boxes, ~0% flat grey void):
  Top Row    (y=+6): [IsaacLab 14cm Pyramid]   [RoboGauge 18cm Stairs]   [unitree 14cm Cross-Stairs]
  Middle Row (y= 0): [Narrow 12cm Y-Stairs]    [Apartment 14cm Stairs]   [RoboGauge Dense Hurdles]
  Bottom Row (y=-6): [IsaacLab 14cm Inv.Pit]   [Irregular 10-18cm Park]  [IsaacLab 5x5 RandomGrid]

Usage:
    python -m morpho_v2.scripts.build_stair_benchmark_arena
    python -m morpho_v2.scripts.build_stair_benchmark_arena --fetch-robogauge
"""

from __future__ import annotations

import argparse
import os
import random
import urllib.request
from typing import List


ROBOGAUGE_RAW = "https://raw.githubusercontent.com/wty-yy/RoboGauge/master/resources/terrains"
ROBOGAUGE_FILES = [
    ("stairs/stairs_3.xml", "stairs_3.xml"),
    ("stairs/stairs_5.xml", "stairs_5.xml"),
    ("obstacle/obstacle_5.xml", "obstacle_5.xml"),
]


def fetch_robogauge_refs(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for rel_url, fname in ROBOGAUGE_FILES:
        url = f"{ROBOGAUGE_RAW}/{rel_url}"
        dst = os.path.join(out_dir, fname)
        print(f"Downloading {url} -> {dst}")
        urllib.request.urlretrieve(url, dst)
    print("Downloaded RoboGauge reference XMLs successfully.")


def _box(
    name: str,
    cx: float,
    cy: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
    mat: str,
) -> str:
    return (
        f'    <geom name="{name}" type="box" '
        f'pos="{cx:.3f} {cy:.3f} {cz:.3f}" size="{hx:.3f} {hy:.3f} {hz:.3f}" '
        f'group="0" material="{mat}" friction="0.9 0.02 0.01"/>'
    )


def build_arena_xml(seed: int = 42) -> str:
    lines: List[str] = [
        '<mujoco model="anymal_c_stair_benchmark_quilt_18x18">',
        '  <include file="anymal_c_v2.xml"/>',
        "",
        "  <visual>",
        '    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>',
        '    <rgba haze="0.15 0.22 0.30 1"/>',
        '    <global azimuth="135" elevation="-35"/>',
        "  </visual>",
        "",
        "  <asset>",
        '    <texture type="skybox" builtin="gradient" rgb1="0.35 0.55 0.78" rgb2="0.06 0.09 0.14" width="512" height="3072"/>',
        '    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.24 0.27 0.31" rgb2="0.18 0.20 0.24" markrgb="0.55 0.58 0.62" width="300" height="300"/>',
        '    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="12 12" reflectance="0.10"/>',
        '    <material name="wall_mat" rgba="0.64 0.63 0.58 1" roughness="0.8"/>',
        '    <material name="stair_12_mat" rgba="0.36 0.60 0.48 1" roughness="0.7"/>',
        '    <material name="stair_14_mat" rgba="0.68 0.52 0.34 1" roughness="0.7"/>',
        '    <material name="stair_18_mat" rgba="0.74 0.34 0.32 1" roughness="0.7"/>',
        '    <material name="stair_irreg_mat" rgba="0.58 0.42 0.68 1" roughness="0.7"/>',
        '    <material name="pyr_mat" rgba="0.36 0.50 0.64 1" roughness="0.7"/>',
        '    <material name="pit_mat" rgba="0.44 0.52 0.34 1" roughness="0.7"/>',
        '    <material name="cross_mat" rgba="0.30 0.62 0.62 1" roughness="0.7"/>',
        '    <material name="hurdle_mat" rgba="0.82 0.54 0.24 1" roughness="0.65"/>',
        '    <material name="grid_mat" rgba="0.52 0.52 0.58 1" roughness="0.75"/>',
        "  </asset>",
        "",
        "  <worldbody>",
        '    <light pos="0 0 12.0" dir="0 0 -1" directional="true"/>',
        '    <geom name="floor" type="plane" size="0 0 0.05" group="0" material="groundplane" friction="0.9 0.02 0.01"/>',
        "",
        "    <!-- Tight outer perimeter walls right at +/-9.1 m -->",
        '    <geom name="wall_west"  type="box" pos="-9.1 0.0 1.0" size="0.1 9.2 1.0" group="0" material="wall_mat"/>',
        '    <geom name="wall_east"  type="box" pos="9.1 0.0 1.0"  size="0.1 9.2 1.0" group="0" material="wall_mat"/>',
        '    <geom name="wall_south" type="box" pos="0.0 -9.1 1.0" size="9.2 0.1 1.0" group="0" material="wall_mat"/>',
        '    <geom name="wall_north" type="box" pos="0.0 9.1 1.0"  size="9.2 0.1 1.0" group="0" material="wall_mat"/>',
        "",
        "    <!-- [(-6, +6)] 1. Isaac Lab 7-tier 14 cm upright pyramid -->",
    ]
    for k in range(7):
        half = 3.00 - k * 0.30
        lines.append(_box(f"pyr_14cm_{k}", -6.0, 6.0, (k + 0.5) * 0.14, half, half, 0.07, "pyr_mat"))

    lines.append("\n    <!-- [(0, +6)] 2. RoboGauge stairs_5: 8-step 18 cm up/down (X) -->")
    for k in range(8):
        hx = 3.00 - k * 0.30
        lines.append(_box(f"main_stair_18cm_{k}", 0.0, 6.0, (k + 0.5) * 0.18, hx, 3.00, 0.09, "stair_18_mat"))

    lines.append("\n    <!-- [(+6, +6)] 3. unitree_rl_gym: 8-step 14 cm cross-stairs (Y) -->")
    for k in range(8):
        hy = 3.00 - k * 0.30
        lines.append(_box(f"cross_stair_y_{k}", 6.0, 6.0, (k + 0.5) * 0.14, 3.00, hy, 0.07, "cross_mat"))

    lines.append("\n    <!-- [(-6, 0)] 4. Narrow-tread 8-step 12 cm fast flight (Y, tread=0.26) -->")
    for k in range(8):
        hy = 3.00 - k * 0.26
        lines.append(_box(f"main_stair_12cm_{k}", -6.0, 0.0, (k + 0.5) * 0.12, 3.00, hy, 0.06, "stair_12_mat"))

    lines.append("\n    <!-- [(0, 0)] 5. Apartment-matched 8-step 14 cm up/down (X) -->")
    for k in range(8):
        hx = 3.00 - k * 0.30
        lines.append(_box(f"main_stair_14cm_{k}", 0.0, 0.0, (k + 0.5) * 0.14, hx, 3.00, 0.07, "stair_14_mat"))

    lines.append("\n    <!-- [(+6, 0)] 6. RoboGauge obstacle_5 dense raised hurdle curbs -->")
    hurdles = [(3.5, 0.12), (4.5, 0.15), (5.5, 0.17), (6.5, 0.14), (7.5, 0.16), (8.5, 0.13)]
    for idx, (hx_pos, h_top) in enumerate(hurdles):
        lines.append(_box(f"hurdle_{idx}", hx_pos, 0.0, 0.5 * h_top, 0.28, 3.00, 0.5 * h_top, "hurdle_mat"))

    lines.append("\n    <!-- [(-6, -6)] 7. Isaac Lab 5-ring 14 cm inverted pyramid crater -->")
    rings = [
        (0.90, 1.32, 1),
        (1.32, 1.74, 2),
        (1.74, 2.28, 3),
        (2.28, 2.64, 2),
        (2.64, 3.00, 1),
    ]
    for k, (r_in, r_out, mult) in enumerate(rings):
        mid = 0.5 * (r_in + r_out)
        w = 0.5 * (r_out - r_in)
        hz = 0.5 * mult * 0.14
        cx, cy = -6.0, -6.0
        lines.append(_box(f"inv_14cm_r{k}_e", cx + mid, cy, hz, w, r_out, hz, "pit_mat"))
        lines.append(_box(f"inv_14cm_r{k}_w", cx - mid, cy, hz, w, r_out, hz, "pit_mat"))
        lines.append(_box(f"inv_14cm_r{k}_n", cx, cy + mid, hz, r_in, w, hz, "pit_mat"))
        lines.append(_box(f"inv_14cm_r{k}_s", cx, cy - mid, hz, r_in, w, hz, "pit_mat"))

    lines.append("\n    <!-- [(0, -6)] 8. Irregular mixed-rise 8-step parkour flight (X) -->")
    rises = [0.10, 0.16, 0.12, 0.18, 0.14, 0.16, 0.12, 0.15]
    treads = [0.30, 0.26, 0.34, 0.28, 0.32, 0.26, 0.34]
    hx_cur = 3.00
    z_bot = 0.0
    for k, r in enumerate(rises):
        hz = 0.5 * r
        lines.append(_box(f"main_stair_irreg_{k}", 0.0, -6.0, z_bot + hz, hx_cur, 3.00, hz, "stair_irreg_mat"))
        z_bot += r
        if k < len(treads):
            hx_cur -= treads[k]

    lines.append("\n    <!-- [(+6, -6)] 9. Isaac Lab MeshRandomGrid 5x5 stepping grid -->")
    rng = random.Random(seed)
    cell = 1.20
    for r in range(5):
        for c in range(5):
            gx = 6.0 + (r - 2) * cell
            gy = -6.0 + (c - 2) * cell
            h_top = 0.06 if (r == 2 and c == 2) else round(rng.uniform(0.06, 0.19), 3)
            lines.append(_box(f"randgrid_r{r}_c{c}", gx, gy, 0.5 * h_top, 0.5 * cell, 0.5 * cell, 0.5 * h_top, "grid_mat"))

    lines.extend(["  </worldbody>", "</mujoco>", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3x3 seamless wall-to-wall stair mega-arena")
    parser.add_argument(
        "--out",
        type=str,
        default="morpho_v2/assets/anybotics_anymal_c/scene_stair_mastery.xml",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fetch-robogauge",
        action="store_true",
        help="Optionally download raw RoboGauge reference XMLs into assets/external_refs/robogauge/",
    )
    args = parser.parse_args()

    if args.fetch_robogauge:
        fetch_robogauge_refs("morpho_v2/assets/external_refs/robogauge")

    xml_text = build_arena_xml(seed=args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(xml_text)
    print(f"Wrote 102-box 3x3 seamless stair mega-arena -> {args.out}")


if __name__ == "__main__":
    main()
