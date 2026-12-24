#!/usr/bin/env python3
"""Render a recorded Morpho-V2 ROS 2 mission into a 1920x1080 H.264 multi-panel MP4.

Runs under .venv/bin/python (requires mujoco, numpy, PIL, and /usr/bin/ffmpeg).

Layout (1920x1080 dark slate, zero overlap):
  Top banner   (1920x60  @ 0,0)     : Project title, command pill, clock/speed, floor pill
  Main left    (1280x720 @ 0,60)    : MuJoCo 3rd-person offscreen render + HUD chip
  Top right    (640x480  @ 1280,60) : Live onboard /camera/yolo_debug (640x480 native)
  Mid right    (640x240  @ 1280,540): Colorized 33x33 ego_grid + 3D /scene_objects + affordances
  Bottom left  (1280x300 @ 0,780)   : 2D semantic topological map (left) + LLM/Vision log (right)
  Bottom right (640x300  @ 1280,780): Pure-RL HLC/LLC telemetry bars & spec footer
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080

# Palette (modern dark slate)
BG_ROOT = (11, 15, 23)
BG_PANEL = (18, 24, 36)
BG_PANEL_ALT = (23, 31, 46)
BORDER = (44, 56, 78)
TXT_PRIMARY = (236, 242, 248)
TXT_MUTED = (148, 163, 184)
ACCENT_CYAN = (56, 189, 248)
ACCENT_GREEN = (52, 211, 153)
ACCENT_AMBER = (251, 191, 36)
ACCENT_RED = (248, 113, 113)
ACCENT_INDIGO = (129, 140, 248)

MODE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "STOP": (148, 163, 184),
    "MOVE_DIR": (56, 189, 248),
    "TURN": (251, 191, 36),
    "CLIMB_STAIRS": (167, 139, 250),
    "EXPLORE": (52, 211, 153),
    "GOTO_SPOT": (96, 165, 250),
    "USER": (244, 114, 182),
}


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


class Fonts:
    def __init__(self) -> None:
        sans = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        mono = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
        self.title = _load_font(bold, 22)
        self.h2 = _load_font(bold, 15)
        self.body = _load_font(sans, 14)
        self.body_bold = _load_font(bold, 14)
        self.small = _load_font(sans, 12)
        self.small_bold = _load_font(bold, 12)
        self.mono = _load_font(mono, 13)
        self.mono_sm = _load_font(mono, 12)
        self.badge = _load_font(bold, 16)


def _floor_label(base_z: float) -> Tuple[str, Tuple[int, int, int]]:
    if base_z < 0.78:
        return "DOWNSTAIRS", ACCENT_CYAN
    if base_z < 1.18:
        return "LOWER STAIRS / PLATFORM", ACCENT_AMBER
    if base_z < 1.52:
        return "STAIRS → 2ND FLOOR", ACCENT_INDIGO
    if base_z >= 1.92:
        return "UPSTAIRS · LOFT", ACCENT_GREEN
    return "UPSTAIRS · 2ND FLOOR", ACCENT_GREEN


def _quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def _parse_apartment_geoms(xml_path: str) -> List[Tuple[str, float, float, float, float, str]]:
    """Extract 2D top-down rectangles (name, x0, x1, y0, y1, kind) from demo_apartment.xml."""
    rects: List[Tuple[str, float, float, float, float, str]] = []
    if not os.path.exists(xml_path):
        return rects
    tree = ET.parse(xml_path)
    for g in tree.getroot().iter("geom"):
        name = g.attrib.get("name", "")
        gtype = g.attrib.get("type", "")
        pos_s = g.attrib.get("pos", "")
        size_s = g.attrib.get("size", "")
        if gtype != "box" or not pos_s or not size_s:
            continue
        pos = [float(v) for v in pos_s.split()]
        sz = [float(v) for v in size_s.split()]
        if len(pos) < 3 or len(sz) < 3:
            continue
        x0, x1 = pos[0] - sz[0], pos[0] + sz[0]
        y0, y1 = pos[1] - sz[1], pos[1] + sz[1]
        if "floor" in name or "ground" in name:
            continue
        if "loft_deck" in name:
            kind = "loft"
        elif "stair" in name or "pyramid" in name:
            kind = "stair"
        elif "wall" in name:
            kind = "wall"
        elif "obj_" in name or "obs_" in name:
            kind = "obs"
        else:
            continue
        rects.append((name, x0, x1, y0, y1, kind))
    return rects


def _draw_ego_grid_img(ego: np.ndarray, size: int = 198) -> Image.Image:
    """Colorize [3, 33, 33] ego_grid (rel_z, stair_mask, obs/unk/free)."""
    if ego.shape != (3, 33, 33):
        ego = np.zeros((3, 33, 33), dtype=np.float32)
    rel_z = ego[0].astype(np.float32)
    stair = ego[1].astype(np.float32)
    occ = ego[2].astype(np.float32)

    rgb = np.zeros((33, 33, 3), dtype=np.uint8)
    # Free floor shaded subtly by relative height
    h_shade = np.clip(58 + rel_z * 60.0, 28, 125).astype(np.uint8)
    rgb[:, :, 0] = h_shade
    rgb[:, :, 1] = np.clip(h_shade.astype(np.int32) + 12, 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(h_shade.astype(np.int32) + 26, 0, 255).astype(np.uint8)

    # Unknown cells (~0.5)
    unk = (occ > 0.35) & (occ < 0.72)
    rgb[unk] = (24, 30, 44)

    # Stairs
    st_mask = stair > 0.45
    rgb[st_mask] = (245, 178, 38)

    # Obstacles
    obs_mask = occ >= 0.72
    rgb[obs_mask] = (239, 78, 78)

    # extract_ego_grid uses ij: ix outer (0 rear -> 32 front), iy inner (0 right -> 32 left).
    # Flip both axes so forward (+X) is UP and left (+Y) is LEFT.
    rgb = rgb[::-1, ::-1, :]
    img = Image.fromarray(rgb, mode="RGB").resize((size, size), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    # Subtle grid border & robot chevron at center
    draw.rectangle((0, 0, size - 1, size - 1), outline=BORDER, width=1)
    cx, cy = size // 2, size // 2
    draw.polygon([(cx, cy - 9), (cx - 6, cy + 7), (cx + 6, cy + 7)], fill=ACCENT_CYAN, outline=(10, 14, 22))
    return img


def _render_map_base(
    map_data: Dict[str, Any],
    geoms: List[Tuple[str, float, float, float, float, str]],
    w: int = 620,
    h: int = 260,
) -> Tuple[Image.Image, Any]:
    """Pre-render static apartment layout + semantic topological graph edges."""
    img = Image.new("RGB", (w, h), BG_PANEL_ALT)
    d = ImageDraw.Draw(img)

    x_min, x_max = -10.8, 14.8
    y_min, y_max = -8.6, 8.6
    pad = 14
    sx = (w - 2 * pad) / (x_max - x_min)
    sy = (h - 2 * pad) / (y_max - y_min)
    sc = min(sx, sy)
    ox = (w - (x_max - x_min) * sc) * 0.5
    oy = (h - (y_max - y_min) * sc) * 0.5

    def to_px(wx: float, wy: float) -> Tuple[float, float]:
        return (ox + (wx - x_min) * sc, oy + (y_max - wy) * sc)

    # Floor slab background
    px0, py0 = to_px(-10.0, 8.0)
    px1, py1 = to_px(14.0, -8.0)
    d.rectangle((px0, py0, px1, py1), fill=(26, 35, 52))
    # Upstairs tint (x >= 6.4)
    ux0, uy0 = to_px(6.4, 8.0)
    ux1, uy1 = to_px(14.0, -8.0)
    d.rectangle((ux0, uy0, ux1, uy1), fill=(33, 42, 60))

    # Draw walls, stairs, loft, obstacles
    for kind_filter in ("loft", "stair", "obs", "wall"):
        for _, x0, x1, y0, y1, kind in geoms:
            if kind != kind_filter:
                continue
            a = to_px(x0, y1)
            b = to_px(x1, y0)
            if kind == "loft":
                d.rectangle((a[0], a[1], b[0], b[1]), fill=(78, 62, 48), outline=(146, 114, 82), width=1)
            elif kind == "stair":
                d.rectangle((a[0], a[1], b[0], b[1]), fill=(104, 84, 52), outline=(168, 134, 72), width=1)
            elif kind == "obs":
                d.rectangle((a[0], a[1], b[0], b[1]), fill=(76, 50, 56), outline=(148, 86, 94), width=1)
            elif kind == "wall":
                d.rectangle((a[0], a[1], b[0], b[1]), fill=(120, 134, 156))

    # Green sphere marker on loft for visual reference (NOT a map label)
    gx, gy = to_px(12.6, -5.3)
    d.ellipse((gx - 5, gy - 5, gx + 5, gy + 5), fill=ACCENT_GREEN, outline=(220, 255, 235), width=1)

    # Topological graph edges & nodes
    nodes = {int(n["id"]): n for n in map_data.get("nodes", [])}
    for e in map_data.get("edges", []):
        u, v = nodes.get(int(e["u"])), nodes.get(int(e["v"]))
        if u is None or v is None:
            continue
        col = (245, 178, 38) if e.get("is_stair") else (71, 96, 128)
        d.line([to_px(float(u["x"]), float(u["y"])), to_px(float(v["x"]), float(v["y"]))], fill=col, width=1)

    for n in nodes.values():
        px, py = to_px(float(n["x"]), float(n["y"]))
        r = 2.0 if not n.get("spot") else 4.0
        col = (120, 150, 185) if not n.get("spot") else (186, 206, 230)
        d.ellipse((px - r, py - r, px + r, py + r), fill=col)

    d.rectangle((0, 0, w - 1, h - 1), outline=BORDER, width=1)
    return img, to_px


def _make_bar(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    val: float,
    vmin: float,
    vmax: float,
    color: Tuple[int, int, int],
    actual: Optional[float] = None,
) -> None:
    d.rounded_rectangle((x, y, x + w, y + h), radius=4, fill=(30, 39, 56), outline=BORDER, width=1)
    zero_frac = (0.0 - vmin) / max(1e-6, vmax - vmin)
    zx = x + int(round(max(0.0, min(1.0, zero_frac)) * w))
    v_frac = (max(vmin, min(vmax, val)) - vmin) / max(1e-6, vmax - vmin)
    vx = x + int(round(v_frac * w))
    lo, hi = min(zx, vx), max(zx, vx)
    if hi > lo:
        d.rounded_rectangle((lo, y + 1, hi, y + h - 1), radius=3, fill=color)
    d.line([(zx, y - 1), (zx, y + h + 1)], fill=(148, 163, 184), width=1)
    if actual is not None:
        a_frac = (max(vmin, min(vmax, actual)) - vmin) / max(1e-6, vmax - vmin)
        ax = x + int(round(a_frac * w))
        d.line([(ax, y - 2), (ax, y + h + 2)], fill=(255, 255, 255), width=2)


def _generate_synthetic_session(xml_path: str, fps: float = 20.0, dur_s: float = 3.0):
    """Create a short synthetic walk for zero-dependency pipeline smoke verification."""
    n = int(round(fps * dur_s))
    ts = np.linspace(0.0, dur_s, n, dtype=np.float32)
    q_nom = np.array(
        [0.0, 0.4, -0.8, 0.0, 0.4, -0.8, 0.0, -0.4, 0.8, 0.0, -0.4, 0.8],
        dtype=np.float32,
    )
    qpos = np.zeros((n, 19), dtype=np.float32)
    vel = np.zeros((n, 3), dtype=np.float32)
    cmd = np.zeros((n, 3), dtype=np.float32)
    ego = np.zeros((n, 3, 33, 33), dtype=np.float16)
    ego[:, 2, :, :] = 0.0
    ego[:, 2, 29:33, :] = 1.0  # synthetic wall ahead (+X front is ix=32)
    ego[:, 1, 20:26, 10:23] = 1.0

    for i, t in enumerate(ts):
        frac = float(t / max(dur_s, 1e-6))
        x = 9.2 + 2.2 * frac
        y = -5.3 + 0.15 * math.sin(2.0 * math.pi * frac)
        z = 1.66 + 0.36 * max(0.0, min(1.0, (x - 10.3) / 0.8))
        yaw = 0.05 * math.cos(2.0 * math.pi * frac)
        qpos[i, :3] = [x, y, z]
        qpos[i, 3:7] = [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]
        swing = 0.25 * math.sin(2.0 * math.pi * 2.0 * t)
        q = q_nom.copy()
        q[1] += swing
        q[10] += swing
        q[4] -= swing
        q[7] -= swing
        qpos[i, 7:] = q
        vel[i] = [0.55, 0.02, 0.08]
        cmd[i] = [0.60, 0.0, 0.10]

    events = {
        "fps": fps,
        "command": "find green sphere",
        "num_frames": n,
        "duration_s": dur_s,
        "llm_log": [
            {"t": 0.0, "mode": "USER", "target": "", "done": False, "reason": "> find green sphere", "latency_ms": 0.0},
            {"t": 0.4, "mode": "GOTO_SPOT", "target": "upstairs_north_east", "done": False, "reason": "Spotted elevated green_sphere -> routing via west loft stairs", "latency_ms": 0.0},
            {"t": 2.4, "mode": "STOP", "target": "", "done": True, "reason": "Found green_sphere (plant) at 1.02m!", "latency_ms": 0.0},
        ],
        "frames": [
            {
                "cam_idx": -1,
                "hlc_mode": "MOVE_DIR" if t < 2.4 else "STOP",
                "hlc_intent": {"mode": "MOVE_DIR" if t < 2.4 else "STOP"},
                "affordances": {"clear_F": 1, "clear_L": 1, "clear_R": 1, "clear_B": 1, "stair_F": int(t < 1.5), "stair_L": 0, "stair_R": 0, "blocked": 0},
                "scene_objects": [{"label": "green_sphere (plant)", "dist_m": round(max(1.02, 3.4 - 0.9 * t), 2), "bearing_deg": round(3.0 * math.sin(t), 1)}],
                "active_spot": "upstairs_north_east" if t < 2.4 else "",
                "searched_areas": ["downstairs_south_center", "downstairs_north_east", "upstairs_south_west", "upstairs_north_west"],
                "done": bool(t >= 2.4),
            }
            for t in ts
        ],
    }
    return ts, qpos, vel, cmd, ego, events, None


def _resolve_session_dir(session_arg: str) -> str:
    if session_arg != "latest":
        return os.path.abspath(session_arg)
    candidates = sorted(
        d for d in glob.glob(os.path.join("morpho_v2", "demo_captures", "*")) if os.path.isdir(d)
    )
    if not candidates:
        raise FileNotFoundError("No recorded sessions found in morpho_v2/demo_captures/.")
    return os.path.abspath(candidates[-1])


def _load_session(session_dir: str):
    traj = np.load(os.path.join(session_dir, "trajectory.npz"))
    with open(os.path.join(session_dir, "events.json"), "r", encoding="utf-8") as f:
        events = json.load(f)
    return (
        traj["timestamps"],
        traj["qpos"],
        traj["vel"],
        traj["cmd_vel"],
        traj["ego_grid"],
        events,
        os.path.join(session_dir, "frames"),
    )


def render_video(args: argparse.Namespace) -> None:
    if args.dry_run_synthetic:
        ts, qpos, vel, cmd, ego, events, frames_dir = _generate_synthetic_session(args.xml)
    else:
        sdir = _resolve_session_dir(args.session)
        print(f"[RENDER] Loading session: {sdir}")
        ts, qpos, vel, cmd, ego, events, frames_dir = _load_session(sdir)

    duration_s = float(ts[-1]) if len(ts) > 0 else 0.0
    if duration_s <= 0.0 or len(ts) < 2:
        raise ValueError("Captured session has fewer than 2 frames.")

    speed = max(0.25, float(args.speed))
    out_fps = max(10, int(args.fps))
    out_dur_s = duration_s / speed
    num_out = max(1, int(round(out_dur_s * out_fps)))
    print(
        f"[RENDER] Input: {len(ts)} samples ({duration_s:.1f}s) | speed={speed:.2f}x | "
        f"Output: {num_out} frames @ {out_fps} fps ({out_dur_s:.1f}s) -> {args.out}"
    )

    # Load MuJoCo model & offscreen 1280x720 renderer
    model = mujoco.MjModel.from_xml_path(args.xml)
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=1280)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_mode = str(args.camera_mode)
    if cam_mode == "overview":
        cam.distance = 24.0
        cam.elevation = -72.0
        cam.azimuth = 0.0
        lookat_smooth = np.array([2.0, 0.0, 0.8], dtype=np.float64)
    elif cam_mode == "chase":
        cam.distance = 4.2
        cam.elevation = -34.0
        cam.azimuth = 152.0
        lookat_smooth = qpos[0, :3].astype(np.float64).copy()
        lookat_smooth[2] += 0.15
    else:  # "top" (steep high-angle tracking camera — zero wall occlusion)
        cam.distance = 8.5
        cam.elevation = -68.0
        cam.azimuth = 0.0
        lookat_smooth = qpos[0, :3].astype(np.float64).copy()
        lookat_smooth[2] += 0.15

    # Load map & apartment geometry
    map_data: Dict[str, Any] = {"nodes": [], "edges": []}
    if os.path.exists(args.map):
        with open(args.map, "r", encoding="utf-8") as f:
            map_data = json.load(f)
    spot_coords = {
        str(n["spot"]): (float(n["x"]), float(n["y"]))
        for n in map_data.get("nodes", [])
        if n.get("spot")
    }
    total_spots = max(1, len(spot_coords))
    geoms = _parse_apartment_geoms(args.xml)
    map_base, to_px = _render_map_base(map_data, geoms, w=620, h=256)

    fonts = Fonts()
    proc = None
    if not args.only_preview:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        ff_cmd = [
            "/usr/bin/ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}",
            "-r", str(out_fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            args.out,
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

    cam_cache_idx = -999
    cam_cache_img = Image.new("RGB", (640, 480), (16, 22, 34))
    head_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    synth_cam_renderer = None
    if args.dry_run_synthetic and head_cam_id >= 0:
        synth_cam_renderer = mujoco.Renderer(model, height=480, width=640)

    llm_log: List[Dict[str, Any]] = list(events.get("llm_log", []))
    frames_meta: List[Dict[str, Any]] = list(events.get("frames", []))
    command_str = str(events.get("command", "find green sphere")) or "autonomous"
    preview_frac = max(0.0, min(1.0, float(args.preview_frac)))
    preview_idx = max(0, min(num_out - 1, int(round(preview_frac * (num_out - 1)))))
    out_indices = [preview_idx] if args.only_preview else range(num_out)

    try:
        for out_i in out_indices:
            t_target = min(duration_s, (out_i / max(1, out_fps)) * speed)
            src_idx = int(np.searchsorted(ts, t_target, side="left"))
            src_idx = max(0, min(len(ts) - 1, src_idx))

            qp = qpos[src_idx]
            vl = vel[src_idx]
            cv = cmd[src_idx]
            eg = ego[src_idx]
            meta = frames_meta[src_idx] if src_idx < len(frames_meta) else {}

            # Update MuJoCo state & smooth camera
            data.qpos[: min(model.nq, qp.shape[0])] = qp[: model.nq]
            mujoco.mj_forward(model, data)

            if cam_mode == "overview":
                cam.lookat[:] = [2.0, 0.0, 0.8]
                cam.elevation = -72.0
                cam.distance = 24.0
                cam.azimuth = 0.0
            elif cam_mode == "chase":
                tgt_look = np.array([qp[0], qp[1], qp[2] + 0.15], dtype=np.float64)
                lookat_smooth = 0.88 * lookat_smooth + 0.12 * tgt_look
                cam.lookat[:] = lookat_smooth
                desired_elev = -42.0 if qp[2] > 1.35 else -32.0
                cam.elevation = 0.94 * cam.elevation + 0.06 * desired_elev
                cam.distance = 4.5 if qp[2] > 1.35 else 4.0
                cam.azimuth = 152.0 + 14.0 * math.sin(0.05 * t_target)
            else:  # "top" — high-angle tracking camera clears all 3.0 m walls
                tgt_x = max(-7.5, min(11.5, float(qp[0])))
                tgt_y = max(-5.8, min(5.8, float(qp[1])))
                tgt_look = np.array([tgt_x, tgt_y, float(qp[2]) + 0.15], dtype=np.float64)
                if args.only_preview:
                    lookat_smooth = tgt_look
                else:
                    lookat_smooth = 0.90 * lookat_smooth + 0.10 * tgt_look
                cam.lookat[:] = lookat_smooth
                cam.elevation = -68.0
                cam.distance = 8.5
                cam.azimuth = 0.0

            renderer.update_scene(data, camera=cam)
            main_rgb = renderer.render()

            # Load onboard camera frame (or synthetic head_cam preview)
            c_idx = int(meta.get("cam_idx", -1))
            if frames_dir is not None and c_idx >= 0 and c_idx != cam_cache_idx:
                jpg = os.path.join(frames_dir, f"cam_{c_idx:06d}.jpg")
                if os.path.exists(jpg):
                    loaded = Image.open(jpg).convert("RGB")
                    if loaded.size != (640, 480):
                        loaded = loaded.resize((640, 480), Image.BILINEAR)
                    cam_cache_img = loaded
                    cam_cache_idx = c_idx
            elif synth_cam_renderer is not None and head_cam_id >= 0:
                synth_cam_renderer.update_scene(data, camera="head_cam")
                cam_cache_img = Image.fromarray(synth_cam_renderer.render(), mode="RGB")

            # Compose 1920x1080 frame
            canvas = Image.new("RGB", (W, H), BG_ROOT)
            draw = ImageDraw.Draw(canvas)

            # 1. Top Banner (1920x60)
            draw.rectangle((0, 0, W, 60), fill=(15, 21, 32))
            draw.line([(0, 59), (W, 59)], fill=BORDER, width=1)
            draw.text((22, 17), "MORPHO-V2", font=fonts.title, fill=ACCENT_CYAN)
            draw.text(
                (180, 21),
                "·  Zero-Object-Map LLM Search  +  Pure-RL FiLM HLC  +  Metric HeteroGNN",
                font=fonts.h2,
                fill=TXT_PRIMARY,
            )

            # Command pill (auto-sized with exact textlength)
            cmd_txt = f'CMD: "{command_str}"'
            cmd_tw = int(math.ceil(draw.textlength(cmd_txt, font=fonts.body_bold)))
            cmd_w = max(180, cmd_tw + 28)
            cx0 = 1424 - cmd_w
            draw.rounded_rectangle((cx0, 12, cx0 + cmd_w, 48), radius=8, fill=(28, 38, 56), outline=ACCENT_INDIGO, width=1)
            draw.text((cx0 + 14, 21), cmd_txt, font=fonts.body_bold, fill=TXT_PRIMARY)

            # Floor pill
            fl_text, fl_col = _floor_label(float(qp[2]))
            draw.rounded_rectangle((1440, 12, 1690, 48), radius=8, fill=(24, 34, 48), outline=fl_col, width=1)
            draw.text((1458, 21), fl_text, font=fonts.small_bold, fill=fl_col)

            # Clock + speed badge
            mm, ss = divmod(int(t_target), 60)
            spd_txt = f"{mm:02d}:{ss:02d}  ({speed:.1f}x)" if abs(speed - 1.0) > 1e-2 else f"{mm:02d}:{ss:02d}  LIVE"
            draw.rounded_rectangle((1706, 12, 1898, 48), radius=8, fill=(24, 34, 48), outline=BORDER, width=1)
            draw.text((1730, 20), spd_txt, font=fonts.badge, fill=TXT_PRIMARY)

            # 2. Main 3rd-Person MuJoCo View (1280x720 @ 0,60)
            canvas.paste(Image.fromarray(main_rgb, mode="RGB"), (0, 60))
            draw.rectangle((0, 60, 1279, 779), outline=BORDER, width=1)

            # Subtle overlay telemetry chip (top-left of 3D view)
            hlc_mode = str(meta.get("hlc_mode", "STOP")).upper()
            mode_col = MODE_COLORS.get(hlc_mode, ACCENT_CYAN)
            spd_xy = math.hypot(float(vl[0]), float(vl[1]))
            overlay = Image.new("RGBA", (310, 46), (11, 15, 23, 195))
            od = ImageDraw.Draw(overlay)
            od.rounded_rectangle((0, 0, 309, 45), radius=8, outline=(*mode_col, 220), width=1)
            od.text((14, 14), f"HLC: {hlc_mode:<12s}  Z={qp[2]:.2f}m  v={spd_xy:.2f}m/s", font=fonts.mono_sm, fill=TXT_PRIMARY)
            canvas.paste(overlay, (18, 78), overlay)

            if meta.get("done", False):
                done_ov = Image.new("RGBA", (420, 56), (16, 48, 36, 225))
                dd = ImageDraw.Draw(done_ov)
                dd.rounded_rectangle((0, 0, 419, 55), radius=10, outline=(*ACCENT_GREEN, 255), width=2)
                dd.text((22, 17), "TARGET FOUND  ·  STOP (done=true)", font=fonts.badge, fill=ACCENT_GREEN)
                canvas.paste(done_ov, (430, 82), done_ov)

            # 3. Top-Right: Onboard Camera (640x480 @ 1280,60)
            canvas.paste(cam_cache_img, (1280, 60))
            cam_hdr = Image.new("RGBA", (640, 30), (11, 15, 23, 200))
            chd = ImageDraw.Draw(cam_hdr)
            chd.text((12, 8), "ONBOARD HEAD_CAM (50 Hz)  ·  HSV COLOR+SHAPE + ASYNC YOLOv8n", font=fonts.small_bold, fill=TXT_PRIMARY)
            canvas.paste(cam_hdr, (1280, 60), cam_hdr)
            draw.rectangle((1280, 60, 1919, 539), outline=BORDER, width=1)

            # 4. Mid-Right: Ego Grid + 3D Scene Objects + Affordances (640x240 @ 1280,540)
            draw.rectangle((1280, 540, 1919, 779), fill=BG_PANEL, outline=BORDER, width=1)
            ego_img = _draw_ego_grid_img(eg, size=190)
            canvas.paste(ego_img, (1298, 574))
            draw.text((1298, 550), "EGO GRID (3×33×33 · 25 Hz)", font=fonts.small_bold, fill=ACCENT_CYAN)

            # Legend under ego grid? Compact row at right
            draw.text((1508, 550), "FUSED 3D /scene_objects", font=fonts.small_bold, fill=ACCENT_CYAN)
            objs = meta.get("scene_objects", [])
            if objs:
                for k, o in enumerate(objs[:4]):
                    lbl = str(o.get("label", ""))[:24]
                    dm = float(o.get("dist_m", 0.0))
                    br = float(o.get("bearing_deg", 0.0))
                    col = ACCENT_GREEN if ("green" in lbl or "plant" in lbl) else TXT_PRIMARY
                    draw.text(
                        (1508, 576 + k * 22),
                        f"{lbl:<20s} {dm:4.2f}m  {br:+4.0f}°",
                        font=fonts.mono_sm,
                        fill=col,
                    )
            else:
                draw.text((1508, 582), "(none in camera FOV)", font=fonts.mono_sm, fill=TXT_MUTED)

            # LiDAR Affordance chips
            aff = meta.get("affordances", {})
            draw.text((1508, 676), "LiDAR AFFORDANCES", font=fonts.small_bold, fill=TXT_MUTED)
            chips = [
                ("F", bool(aff.get("clear_F", 1)), ACCENT_GREEN),
                ("L", bool(aff.get("clear_L", 1)), ACCENT_GREEN),
                ("R", bool(aff.get("clear_R", 1)), ACCENT_GREEN),
                ("B", bool(aff.get("clear_B", 1)), ACCENT_GREEN),
                ("ST-F", bool(aff.get("stair_F", 0)), ACCENT_AMBER),
                ("ST-L", bool(aff.get("stair_L", 0)), ACCENT_AMBER),
                ("ST-R", bool(aff.get("stair_R", 0)), ACCENT_AMBER),
                ("BLK", bool(aff.get("blocked", 0)), ACCENT_RED),
            ]
            for idx_c, (label, active, act_col) in enumerate(chips):
                row, col_i = divmod(idx_c, 4)
                bx = 1508 + col_i * 98
                by = 700 + row * 32
                bg = (26, 52, 42) if (active and act_col == ACCENT_GREEN) else (
                    (58, 46, 22) if (active and act_col == ACCENT_AMBER) else (
                        (62, 26, 28) if (active and act_col == ACCENT_RED) else (26, 33, 46)
                    )
                )
                fg = act_col if active else (90, 104, 124)
                draw.rounded_rectangle((bx, by, bx + 88, by + 24), radius=5, fill=bg, outline=fg if active else BORDER, width=1)
                draw.text((bx + 10, by + 5), f"{label}: {'ON' if active else '--'}", font=fonts.mono_sm, fill=fg)

            # 5. Bottom-Left: 2D Semantic Topological Map (640x300 @ 0,780)
            draw.rectangle((0, 780, 639, 1079), fill=BG_PANEL, outline=BORDER, width=1)
            searched = set(meta.get("searched_areas", []))
            draw.text((14, 790), "SEMANTIC TOPOLOGICAL MAP  (ZERO PRE-LABELED OBJECTS)", font=fonts.small_bold, fill=ACCENT_CYAN)
            draw.text((488, 790), f"SCANNED {len(searched):2d}/{total_spots}", font=fonts.small_bold, fill=ACCENT_GREEN)

            m_img = map_base.copy()
            md = ImageDraw.Draw(m_img)
            # Robot trail up to src_idx
            step_stride = max(1, src_idx // 250)
            trail_pts = [to_px(float(qpos[k, 0]), float(qpos[k, 1])) for k in range(0, src_idx + 1, step_stride)]
            if len(trail_pts) >= 2:
                md.line(trail_pts, fill=ACCENT_CYAN, width=2)
            # Searched area rings
            for sp in searched:
                if sp in spot_coords:
                    sx_p, sy_p = to_px(*spot_coords[sp])
                    md.ellipse((sx_p - 6, sy_p - 6, sx_p + 6, sy_p + 6), fill=ACCENT_GREEN, outline=(220, 255, 235), width=1)
            # Active target spot highlight
            act_sp = str(meta.get("active_spot", ""))
            if act_sp and act_sp in spot_coords:
                ax_p, ay_p = to_px(*spot_coords[act_sp])
                md.ellipse((ax_p - 10, ay_p - 10, ax_p + 10, ay_p + 10), outline=ACCENT_AMBER, width=2)
            # Robot marker + heading arrow
            rx, ry = to_px(float(qp[0]), float(qp[1]))
            yaw = _quat_to_yaw(float(qp[3]), float(qp[4]), float(qp[5]), float(qp[6]))
            md.line([(rx, ry), (rx + 12 * math.cos(yaw), ry - 12 * math.sin(yaw))], fill=(255, 255, 255), width=2)
            md.ellipse((rx - 5, ry - 5, rx + 5, ry + 5), fill=ACCENT_CYAN, outline=(255, 255, 255), width=1)
            canvas.paste(m_img, (10, 814))

            # 6. Bottom-Center: LLM & Vision Event Log (640x300 @ 640,780)
            draw.rectangle((640, 780, 1279, 1079), fill=BG_PANEL, outline=BORDER, width=1)
            draw.text((656, 790), "LOCAL OLLAMA qwen2.5:3b  &  VISION PLANNER LOG", font=fonts.small_bold, fill=ACCENT_CYAN)
            visible_logs = [e for e in llm_log if float(e.get("t", 0.0)) <= t_target][-9:]
            for r_i, entry in enumerate(visible_logs):
                em, es = divmod(int(entry.get("t", 0.0)), 60)
                emode = str(entry.get("mode", ""))
                ereason = str(entry.get("reason", ""))
                if len(ereason) > 64:
                    ereason = ereason[:61] + "..."
                ec = ACCENT_GREEN if entry.get("done") else MODE_COLORS.get(emode, TXT_PRIMARY)
                line = f"[{em:02d}:{es:02d}] {ereason}"
                draw.text((656, 822 + r_i * 27), line, font=fonts.mono_sm, fill=ec)

            # 7. Bottom-Right: Pure-RL HLC & LLC Telemetry (640x300 @ 1280,780)
            draw.rectangle((1280, 780, 1919, 1079), fill=BG_PANEL, outline=BORDER, width=1)
            draw.text((1298, 790), "PURE-RL HLC & LLC TELEMETRY", font=fonts.small_bold, fill=ACCENT_CYAN)
            draw.rounded_rectangle((1700, 786, 1898, 814), radius=6, fill=(24, 34, 48), outline=mode_col, width=1)
            draw.text((1716, 792), hlc_mode, font=fonts.body_bold, fill=mode_col)

            gauges = [
                ("vx (m/s)", float(cv[0]), -0.45, 0.85, ACCENT_CYAN, float(vl[0])),
                ("vy (m/s)", float(cv[1]), -0.40, 0.40, ACCENT_INDIGO, float(vl[1])),
                ("vw (rad/s)", float(cv[2]), -0.90, 0.90, ACCENT_AMBER, float(vl[2])),
                ("Base Z (m)", float(qp[2]), 0.30, 2.20, ACCENT_GREEN, None),
            ]
            for gi, (g_lbl, g_val, g_lo, g_hi, g_col, g_act) in enumerate(gauges):
                gy = 834 + gi * 44
                draw.text((1298, gy + 3), f"{g_lbl:<11s}", font=fonts.mono_sm, fill=TXT_MUTED)
                _make_bar(draw, 1404, gy + 2, 390, 20, g_val, g_lo, g_hi, g_col, actual=g_act)
                draw.text((1808, gy + 3), f"{g_val:+5.2f}", font=fonts.mono_sm, fill=TXT_PRIMARY)

            draw.line([(1298, 1018), (1898, 1018)], fill=BORDER, width=1)
            draw.text(
                (1298, 1028),
                "LLC HeteroGNN: 0.101 ms CPU   |   HLC FiLM-GRU: 0.063 ms CPU",
                font=fonts.mono_sm,
                fill=TXT_MUTED,
            )
            draw.text(
                (1298, 1048),
                "Control & Perception VRAM: 0 MB   |   100% Pure-RL Guidance",
                font=fonts.mono_sm,
                fill=ACCENT_GREEN,
            )

            if args.preview_frame and (args.only_preview or out_i == preview_idx):
                canvas.save(args.preview_frame)
                print(f"[RENDER] Saved QA preview frame (t={t_target:.1f}s) -> {args.preview_frame}")

            if proc is not None and proc.stdin is not None:
                proc.stdin.write(canvas.tobytes())
                if (out_i + 1) % max(1, out_fps * 5) == 0 or out_i == num_out - 1:
                    print(f"[RENDER] {out_i + 1}/{num_out} frames ({100.0 * (out_i + 1) / num_out:.0f}%)")
    finally:
        rc = 0
        stderr = ""
        if proc is not None and proc.stdin is not None:
            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
        renderer.close()
        if synth_cam_renderer is not None:
            synth_cam_renderer.close()
        if rc != 0:
            print(stderr, file=sys.stderr)
            raise RuntimeError(f"ffmpeg exited with code {rc}")

    if not args.only_preview:
        size_mb = os.path.getsize(args.out) / (1024.0 * 1024.0)
        print(f"[RENDER] Done -> {args.out} ({size_mb:.2f} MB)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Composite recorded Morpho-V2 session into 1080p MP4.")
    p.add_argument("--session", default="latest", help="Capture dir path or 'latest'.")
    p.add_argument("--out", default="docs/demo_llm_search.mp4", help="Output MP4 path.")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 2.5).")
    p.add_argument("--fps", type=int, default=30, help="Output video FPS.")
    p.add_argument(
        "--xml",
        default="morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml",
        help="MuJoCo apartment XML.",
    )
    p.add_argument(
        "--map",
        default="morpho_v2/maps/apartment_map.json",
        help="Semantic topological map JSON.",
    )
    p.add_argument(
        "--camera-mode",
        choices=["top", "overview", "chase"],
        default="top",
        help="3rd-person MuJoCo camera angle: 'top' (high-angle tracking), 'overview' (full building), or 'chase'.",
    )
    p.add_argument("--preview-frame", default="", help="Optional PNG path for visual QA frame.")
    p.add_argument("--preview-frac", type=float, default=0.5, help="Fraction [0..1] of timeline for preview frame.")
    p.add_argument(
        "--only-preview",
        action="store_true",
        help="Render only --preview-frame without encoding MP4.",
    )
    p.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="Render a 3 s synthetic walk to verify MuJoCo + PIL + ffmpeg pipeline.",
    )
    return p.parse_args()


if __name__ == "__main__":
    render_video(parse_args())
