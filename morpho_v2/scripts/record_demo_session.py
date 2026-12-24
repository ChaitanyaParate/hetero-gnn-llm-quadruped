#!/usr/bin/env python3
"""Record a live Morpho-V2 ROS 2 autonomous mission for offline 1080p video compositing.

Runs under system /usr/bin/python3 (ROS 2 Jazzy + rclpy + cv2 + numpy).
No C++ rebuild required — subscribes purely to existing ROS 2 topics and saves:
  <out_dir>/trajectory.npz   (timestamps, qpos[T,19], vel[T,3], cmd_vel[T,3], ego_grid[T,3,33,33])
  <out_dir>/events.json      (session metadata, llm_log, and per-frame compact telemetry)
  <out_dir>/frames/cam_XXXXXX.jpg  (onboard /camera/yolo_debug frames)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray, String

CANONICAL_JOINTS: List[str] = [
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
]

DEFAULT_Q_NOM = np.array(
    [0.0, 0.4, -0.8, 0.0, 0.4, -0.8, 0.0, -0.4, 0.8, 0.0, -0.4, 0.8],
    dtype=np.float32,
)

_SCANNED_RE = re.compile(r"Scanned\s+([a-zA-Z0-9_]+)")


def _decode_image_to_bgr(msg: Image) -> Optional[np.ndarray]:
    if msg.height <= 0 or msg.width <= 0 or not msg.data:
        return None
    enc = msg.encoding.lower()
    if enc not in ("rgb8", "bgr8"):
        return None
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    expected = msg.height * msg.step
    if buf.size < expected:
        return None
    arr = buf[:expected].reshape((msg.height, msg.step))
    arr = arr[:, : msg.width * 3].reshape((msg.height, msg.width, 3))
    if enc == "rgb8":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr.copy()


class DemoSessionRecorder(Node):
    """Captures synchronized robot kinematics, camera frames, ego grid & LLM/HLC logs."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("demo_session_recorder")
        self.args = args
        self.out_dir = os.path.abspath(args.out_dir)
        self.frames_dir = os.path.join(self.out_dir, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)

        self._t0: Optional[float] = None
        self._cmd_sent = False
        self._cmd_sent_t: Optional[float] = None
        self._done_t: Optional[float] = None
        self._last_log_t = -99.0
        self.finished = False

        # Latest sensor snapshots
        self._has_odom = False
        self._has_joints = False
        self._has_cam = False
        self._cam_from_debug = False
        self._pose = np.array([0.0, 0.0, 0.56, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._vel = np.zeros(3, dtype=np.float32)
        self._joints = DEFAULT_Q_NOM.copy()
        self._cmd_vel = np.zeros(3, dtype=np.float32)
        self._ego_grid = np.full((3, 33, 33), 0.5, dtype=np.float16)
        self._ego_grid[0] = 0.0
        self._ego_grid[1] = 0.0
        self._latest_cam_bgr: Optional[np.ndarray] = None
        self._cam_dirty = False
        self._last_cam_idx = -1

        self._hlc_mode = "STOP"
        self._hlc_intent: Dict[str, Any] = {"mode": "STOP", "dx": 0.0, "dy": 0.0, "turn": 0.0, "speed": 0.0}
        self._affordances: Dict[str, Any] = {}
        self._scene_objects: List[Dict[str, Any]] = []
        self._active_spot = ""
        self._searched_areas: Set[str] = set()
        self._last_done = False

        # Recorded series
        self.timestamps: List[float] = []
        self.qpos_list: List[np.ndarray] = []
        self.vel_list: List[np.ndarray] = []
        self.cmd_list: List[np.ndarray] = []
        self.ego_list: List[np.ndarray] = []
        self.frame_events: List[Dict[str, Any]] = []
        self.llm_log: List[Dict[str, Any]] = []

        self._cmd_pub = self.create_publisher(String, "/user_command", 10)

        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self._on_joints, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/yolo_debug", self._on_yolo_debug, 10)
        self.create_subscription(Image, "/camera/image_raw", self._on_image_raw, 10)
        self.create_subscription(Float32MultiArray, "/elevation_map/ego_grid", self._on_ego_grid, 10)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(String, "/hlc/intent", self._on_hlc_intent, 10)
        self.create_subscription(String, "/hlc/affordances", self._on_affordances, 10)
        self.create_subscription(String, "/scene_objects", self._on_scene_objects, 10)
        self.create_subscription(String, "/llm/status", self._on_llm_status, 10)
        self.create_subscription(String, "/user_command", self._on_user_command, 10)

        period = 1.0 / max(1.0, float(args.fps))
        self.create_timer(period, self._tick)

        self.get_logger().info(
            f"DemoSessionRecorder ready | out={self.out_dir} | fps={args.fps:.1f} | "
            f"cmd={args.command!r} | waiting for /odom, /joint_states, /camera..."
        )

    def _elapsed(self) -> float:
        if self._t0 is None:
            return 0.0
        return max(0.0, time.monotonic() - self._t0)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        tw = msg.twist.twist
        self._pose[:] = [p.x, p.y, p.z, q.w, q.x, q.y, q.z]
        self._vel[:] = [tw.linear.x, tw.linear.y, tw.angular.z]
        self._has_odom = True

    def _on_joints(self, msg: JointState) -> None:
        if not msg.name or not msg.position:
            return
        name_to_pos = dict(zip(msg.name, msg.position))
        for i, jn in enumerate(CANONICAL_JOINTS):
            if jn in name_to_pos:
                self._joints[i] = float(name_to_pos[jn])
        self._has_joints = True

    def _on_yolo_debug(self, msg: Image) -> None:
        img = _decode_image_to_bgr(msg)
        if img is not None:
            self._latest_cam_bgr = img
            self._cam_dirty = True
            self._has_cam = True
            self._cam_from_debug = True

    def _on_image_raw(self, msg: Image) -> None:
        if self._cam_from_debug:
            return
        img = _decode_image_to_bgr(msg)
        if img is not None:
            self._latest_cam_bgr = img
            self._cam_dirty = True
            self._has_cam = True

    def _on_ego_grid(self, msg: Float32MultiArray) -> None:
        if len(msg.data) == 3 * 33 * 33:
            self._ego_grid = np.asarray(msg.data, dtype=np.float16).reshape((3, 33, 33)).copy()

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._cmd_vel[:] = [msg.linear.x, msg.linear.y, msg.angular.z]

    def _on_hlc_intent(self, msg: String) -> None:
        raw = msg.data.strip()
        if not raw:
            return
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    self._hlc_intent = parsed
                    self._hlc_mode = str(parsed.get("mode", self._hlc_mode)).upper()
            except json.JSONDecodeError:
                pass
        else:
            self._hlc_mode = raw.upper()
            self._hlc_intent = {"mode": self._hlc_mode}

    def _on_affordances(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            if isinstance(parsed, dict):
                self._affordances = parsed
        except json.JSONDecodeError:
            pass

    def _on_scene_objects(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            objs = parsed.get("objects", []) if isinstance(parsed, dict) else []
            if isinstance(objs, list):
                compact = []
                for o in objs[:6]:
                    if not isinstance(o, dict):
                        continue
                    compact.append(
                        {
                            "label": str(o.get("label", "")),
                            "dist_m": round(float(o.get("dist_m", 0.0)), 2),
                            "bearing_deg": round(float(o.get("bearing_deg", 0.0)), 1),
                        }
                    )
                self._scene_objects = compact
        except json.JSONDecodeError:
            pass

    def _on_user_command(self, msg: String) -> None:
        cmd = msg.data.strip()
        if not cmd:
            return
        t = self._elapsed()
        self.llm_log.append(
            {
                "t": round(t, 2),
                "mode": "USER",
                "target": "",
                "done": False,
                "reason": f"> {cmd}",
                "latency_ms": 0.0,
            }
        )
        if not self._cmd_sent:
            self._cmd_sent = True
            self._cmd_sent_t = t

    def _on_llm_status(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            if not isinstance(parsed, dict):
                return
        except json.JSONDecodeError:
            return

        t = self._elapsed()
        mode = str(parsed.get("mode", "STOP")).upper()
        target = str(parsed.get("target", ""))
        done = bool(parsed.get("done", False))
        reason = str(parsed.get("reason", ""))
        lat = float(parsed.get("latency_ms", 0.0))

        if target:
            self._active_spot = target
        elif mode == "STOP" and done:
            self._active_spot = ""

        m_scan = _SCANNED_RE.search(reason)
        if m_scan:
            self._searched_areas.add(m_scan.group(1))

        self.llm_log.append(
            {
                "t": round(t, 2),
                "mode": mode,
                "target": target,
                "done": done,
                "reason": reason,
                "latency_ms": round(lat, 1),
            }
        )
        self._last_done = done

        if done and self._cmd_sent and self._done_t is None:
            if self._cmd_sent_t is None or (t - self._cmd_sent_t) >= 0.5:
                self._done_t = t
                self.get_logger().info(
                    f"[REC] Mission done at t={t:.1f}s ({reason}) — recording {self.args.post_done_s:.1f}s tail..."
                )

    def _tick(self) -> None:
        if self.finished:
            return
        if not (self._has_odom and self._has_joints and self._has_cam):
            return

        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
            self.get_logger().info(
                f"[REC] Sensors live (yolo_debug={self._cam_from_debug})! Recording started."
            )

        t = now - self._t0

        # Auto-publish command after warmup
        if (
            self.args.command
            and not self._cmd_sent
            and t >= float(self.args.warmup_s)
        ):
            msg = String()
            msg.data = self.args.command
            self._cmd_pub.publish(msg)
            self._cmd_sent = True
            self._cmd_sent_t = t
            self.get_logger().info(f"[REC] Published /user_command: {self.args.command!r}")

        # Save onboard camera JPEG when a fresh frame arrived
        if self._latest_cam_bgr is not None and (self._cam_dirty or self._last_cam_idx < 0):
            cam_idx = self._last_cam_idx + 1
            out_jpg = os.path.join(self.frames_dir, f"cam_{cam_idx:06d}.jpg")
            cv2.imwrite(out_jpg, self._latest_cam_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            self._last_cam_idx = cam_idx
            self._cam_dirty = False

        qpos = np.concatenate([self._pose, self._joints]).astype(np.float32)
        self.timestamps.append(float(t))
        self.qpos_list.append(qpos)
        self.vel_list.append(self._vel.copy())
        self.cmd_list.append(self._cmd_vel.copy())
        self.ego_list.append(self._ego_grid.copy())

        self.frame_events.append(
            {
                "cam_idx": int(self._last_cam_idx),
                "hlc_mode": self._hlc_mode,
                "hlc_intent": dict(self._hlc_intent),
                "affordances": dict(self._affordances),
                "scene_objects": list(self._scene_objects),
                "active_spot": self._active_spot,
                "searched_areas": sorted(self._searched_areas),
                "done": bool(self._last_done),
            }
        )

        if t - self._last_log_t >= 2.0:
            self._last_log_t = t
            spot_str = f"->{self._active_spot}" if self._active_spot else ""
            self.get_logger().info(
                f"[REC] {t:5.1f}s | frames={len(self.timestamps):4d} | z={qpos[2]:.2f}m | "
                f"hlc={self._hlc_mode}{spot_str} | scanned={len(self._searched_areas)}/15"
            )

        if self._done_t is not None and (t - self._done_t) >= float(self.args.post_done_s):
            self.get_logger().info("[REC] Post-done tail complete — finishing capture.")
            self.finished = True
        elif t >= float(self.args.max_duration_s):
            self.get_logger().warn("[REC] Reached --max-duration-s — finishing capture.")
            self.finished = True

    def save(self) -> None:
        n = len(self.timestamps)
        if n == 0:
            self.get_logger().warn("[REC] No frames captured; nothing saved.")
            return

        traj_path = os.path.join(self.out_dir, "trajectory.npz")
        np.savez_compressed(
            traj_path,
            timestamps=np.asarray(self.timestamps, dtype=np.float32),
            qpos=np.stack(self.qpos_list, axis=0),
            vel=np.stack(self.vel_list, axis=0),
            cmd_vel=np.stack(self.cmd_list, axis=0),
            ego_grid=np.stack(self.ego_list, axis=0),
        )

        events_path = os.path.join(self.out_dir, "events.json")
        payload = {
            "fps": float(self.args.fps),
            "command": str(self.args.command),
            "num_frames": n,
            "num_cam_jpegs": self._last_cam_idx + 1,
            "duration_s": round(float(self.timestamps[-1]), 3),
            "llm_log": self.llm_log,
            "frames": self.frame_events,
        }
        with open(events_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        self.get_logger().info(
            f"[REC] Saved {n} frames ({self.timestamps[-1]:.1f}s) -> {self.out_dir}"
        )


def parse_args() -> argparse.Namespace:
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    default_out = os.path.join("morpho_v2", "demo_captures", f"find_green_sphere_{ts}")
    p = argparse.ArgumentParser(description="Record live Morpho-V2 ROS 2 mission for MP4 rendering.")
    p.add_argument("--out-dir", default=default_out, help="Output directory for captured session.")
    p.add_argument(
        "--command",
        default="find green sphere",
        help="Command auto-published to /user_command after warmup (empty string to trigger manually).",
    )
    p.add_argument("--fps", type=float, default=20.0, help="Capture sample rate (Hz).")
    p.add_argument("--warmup-s", type=float, default=2.0, help="Delay before auto-publishing command.")
    p.add_argument("--post-done-s", type=float, default=4.0, help="Seconds to record after done=true.")
    p.add_argument("--max-duration-s", type=float, default=300.0, help="Safety timeout (seconds).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = DemoSessionRecorder(args)
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        node.get_logger().info("[REC] Stopped by Ctrl-C — saving captured session...")
    finally:
        node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
