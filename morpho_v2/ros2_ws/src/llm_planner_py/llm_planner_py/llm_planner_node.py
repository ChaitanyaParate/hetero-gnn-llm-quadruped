"""ROS 2 Jazzy node connecting local Ollama qwen2.5:3b + Semantic Topological Map to HLC."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
from typing import Any, Dict, List, Optional, Set, Tuple

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from .map_recorder import build_map_markers
from .planner_core import (
    DEFAULT_STOP_INTENT,
    SYSTEM_PROMPT,
    ObjectMemory,
    OllamaClient,
    VisualApproachTracker,
    build_user_prompt,
    classify_floor,
    object_matches_command,
    resolve_search_intent,
    should_route_via_map_to_target,
    to_hlc_intent_json,
    try_fast_command,
    validate_llm_intent,
)
from .semantic_map import DEFAULT_MAP_PATH, SemanticTopologicalMap, TopologicalFollower


class LlmPlannerNode(Node):
    """Coordinates area-by-area search (map) + live camera/YOLO visual approach via qwen2.5:3b."""

    def __init__(self) -> None:
        super().__init__("llm_planner_node")

        ollama_url = str(self.declare_parameter("ollama_url", "http://localhost:11434").value)
        model = str(self.declare_parameter("model", "qwen2.5:3b").value)
        self._plan_rate_hz = max(0.1, float(self.declare_parameter("plan_rate_hz", 1.0).value))
        timeout_s = max(1.0, float(self.declare_parameter("timeout_s", 8.0).value))
        memory_s = max(0.5, float(self.declare_parameter("object_memory_s", 4.0).value))
        map_path = str(self.declare_parameter("map_path", DEFAULT_MAP_PATH).value)

        self._client = OllamaClient(base_url=ollama_url, model=model, timeout_s=timeout_s)
        self._obj_memory = ObjectMemory(memory_s=memory_s)

        if map_path and os.path.exists(map_path):
            self._map = SemanticTopologicalMap.load(map_path)
            spots = [s["spot"] for s in self._map.list_spots()]
            self.get_logger().info(
                f"Loaded semantic map: {len(self._map.nodes)} nodes, {len(self._map.edges)} edges, "
                f"{len(spots)} areas={spots}"
            )
        else:
            self._map = SemanticTopologicalMap()
            self.get_logger().warn(
                f"No map found at '{map_path}'; running in reactive map-free mode."
            )
        self._follower = TopologicalFollower(self._map)
        self._approach = VisualApproachTracker()
        self._approach_cooldown_until: float = 0.0
        self._approach_blocked_pos: Optional[Tuple[float, float, float]] = None

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()

        self._active_mission = False
        self._nav_active = False
        self._searched_areas: Set[str] = set()
        self._user_command = ""
        self._command_ts = 0.0
        self._next_target_check_ts = 0.0
        self._x = 0.0
        self._y = 0.0
        self._base_z = 0.56
        self._yaw = 0.0
        self._affordances: Dict[str, Any] = {"summary": "unknown", "blocked": False}
        self._current_intent: Dict[str, Any] = dict(DEFAULT_STOP_INTENT)

        self._intent_pub = self.create_publisher(String, "/hlc/intent", 10)
        self._status_pub = self.create_publisher(String, "/llm/status", 10)
        self._map_marker_pub = self.create_publisher(MarkerArray, "/semantic_map/markers", 10)

        self.create_subscription(String, "/user_command", self._on_user_command, 10)
        self.create_subscription(String, "/hlc/affordances", self._on_affordances, 10)
        self.create_subscription(String, "/scene_objects", self._on_scene_objects, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)

        self.create_timer(0.1, self._nav_timer_cb)      # 10 Hz visual approach & topological follower
        self.create_timer(1.0, self._publish_map_cb)    # 1 Hz RViz2 map visualization

        self._worker = threading.Thread(target=self._planning_loop, daemon=True)
        self._worker.start()

        self.get_logger().info(
            f"Started llm_planner_node | model={model} | rate={self._plan_rate_hz:.1f} Hz | map={map_path}"
        )

    def _publish_hlc_intent(self, local_intent: Dict[str, Any]) -> None:
        msg = String()
        msg.data = to_hlc_intent_json(local_intent)
        self._intent_pub.publish(msg)

    def _publish_status(
        self,
        intent: Dict[str, Any],
        latency_ms: float = 0.0,
        error: str = "",
    ) -> None:
        payload = {
            "mode": intent.get("mode", "STOP"),
            "target": intent.get("target", ""),
            "scan": bool(intent.get("scan", False)),
            "done": bool(intent.get("done", False)),
            "reason": intent.get("reason", ""),
            "latency_ms": round(latency_ms, 1),
            "error": error,
        }
        msg = String()
        msg.data = json.dumps(payload, separators=(",", ":"))
        self._status_pub.publish(msg)

    def _publish_map_cb(self) -> None:
        if not self._map.nodes:
            return
        with self._lock:
            active_path: List[int] = list(self._follower.path_ids) if self._nav_active else []
        arr = build_map_markers(self._map, self.get_clock().now().to_msg(), active_path=active_path)
        self._map_marker_pub.publish(arr)

    def _nav_timer_cb(self) -> None:
        wake_needed = False
        finished_place = ""
        found_msg = ""
        lost_label = ""
        scanned_area = ""
        scanned_progress = (0, 0)
        stuck_area = ""
        with self._lock:
            if not self._active_mission:
                return
            if self._approach.active:
                hlc_cmd, st = self._approach.step(
                    self._x, self._y, self._base_z, self._yaw, time.monotonic()
                )
                if st == "APPROACHING":
                    self._publish_hlc_intent(hlc_cmd)
                    return
                if st == "ARRIVED":
                    lbl = self._approach.label
                    dist = (
                        math.hypot(
                            self._approach.pos_odom[0] - self._x,
                            self._approach.pos_odom[1] - self._y,
                        )
                        if self._approach.pos_odom is not None
                        else 0.0
                    )
                    self._active_mission = False
                    self._nav_active = False
                    self._follower.reset()
                    self._approach.reset()
                    self._approach_cooldown_until = 0.0
                    self._approach_blocked_pos = None
                    self._current_intent = dict(DEFAULT_STOP_INTENT)
                    self._publish_hlc_intent(DEFAULT_STOP_INTENT)
                    found_msg = f"Found {lbl} at {dist:.2f}m!"
                else:
                    now = time.monotonic()
                    lost_label = self._approach.label
                    lost_pos = self._approach.pos_odom
                    self._approach.reset()
                    self._approach_cooldown_until = now + 10.0
                    self._approach_blocked_pos = (self._x, self._y, self._base_z)
                    rerouted_spot = ""
                    if lost_pos is not None and self._map.nodes:
                        near_info = self._map.nearest_spot_info(*lost_pos)
                        if near_info is not None and self._follower.set_target(
                            near_info["spot"], self._x, self._y, self._base_z, scan_on_arrive=True
                        ):
                            self._nav_active = True
                            rerouted_spot = str(near_info["spot"])
                    if rerouted_spot:
                        lost_label = f"{lost_label} -> {rerouted_spot}"
                    else:
                        self._publish_hlc_intent(DEFAULT_STOP_INTENT)
                        wake_needed = True
            elif not self._nav_active:
                return
            else:
                hlc_cmd, state = self._follower.step(self._x, self._y, self._base_z, self._yaw)
                if state in {"MOVING", "SCANNING", "UNBLOCKING"}:
                    self._publish_hlc_intent(hlc_cmd)
                    return
                if state == "ARRIVED":
                    tgt = self._follower.target_spot
                    was_scan = self._follower.scan_on_arrive
                    self._nav_active = False
                    self._follower.reset()
                    self._publish_hlc_intent(DEFAULT_STOP_INTENT)
                    if was_scan:
                        self._searched_areas.add(tgt)
                        scanned_area = tgt
                        scanned_progress = (len(self._searched_areas), len(self._map.list_spots()))
                        wake_needed = True
                    else:
                        self._active_mission = False
                        self._current_intent = dict(DEFAULT_STOP_INTENT)
                        finished_place = tgt
                elif state == "STUCK":
                    tgt = self._follower.target_spot
                    self._searched_areas.add(tgt)
                    self._nav_active = False
                    self._follower.reset()
                    self._publish_hlc_intent(DEFAULT_STOP_INTENT)
                    stuck_area = tgt
                    wake_needed = True
                else:
                    self._nav_active = False
                    self._follower.reset()
                    wake_needed = True

        if found_msg:
            done_intent = dict(DEFAULT_STOP_INTENT)
            done_intent["reason"] = found_msg
            self._publish_status(done_intent)
            self.get_logger().info(f"[VISION] {found_msg} -> STOP (done=true)")
        elif lost_label:
            if " -> " in lost_label:
                obj_lbl, spot_lbl = lost_label.split(" -> ", 1)
                self._publish_status(
                    {
                        "mode": "GOTO_SPOT",
                        "target": spot_lbl,
                        "scan": True,
                        "done": False,
                        "reason": f"Blocked approaching '{obj_lbl}' -> routing via map to '{spot_lbl}'",
                    }
                )
                self.get_logger().warn(
                    f"[VISION] Blocked approaching '{obj_lbl}' -> routing via map to '{spot_lbl}'"
                )
            else:
                self.get_logger().warn(
                    f"[VISION] Lost / blocked approaching '{lost_label}' -> resuming map route"
                )
        elif finished_place:
            done_intent = dict(DEFAULT_STOP_INTENT)
            done_intent["reason"] = f"Arrived at {finished_place}"
            self._publish_status(done_intent)
            self.get_logger().info(f"[NAV] Arrived at '{finished_place}' (done=true)")
        elif scanned_area:
            n_done, n_total = scanned_progress
            prog_intent = {
                "mode": "STOP",
                "target": "",
                "scan": False,
                "done": False,
                "reason": f"Scanned {scanned_area} ({n_done}/{n_total}) -> next area",
            }
            self._publish_status(prog_intent)
            self.get_logger().info(
                f"[NAV] Finished 360-deg camera scan at '{scanned_area}' ({n_done}/{n_total}) -> picking next area"
            )
        elif stuck_area:
            self.get_logger().warn(
                f"[NAV] Stuck reaching '{stuck_area}' -> skipping and asking LLM for next area"
            )
        if wake_needed:
            self._wake_event.set()

    def _on_user_command(self, msg: String) -> None:
        cmd = msg.data.strip()
        if not cmd:
            return

        fast = try_fast_command(cmd)
        if fast is not None:
            with self._lock:
                self._active_mission = False
                self._nav_active = False
                self._follower.reset()
                self._approach.reset()
                self._approach_cooldown_until = 0.0
                self._approach_blocked_pos = None
                self._user_command = cmd
                self._current_intent = dict(fast)
            self._publish_hlc_intent(fast)
            self._publish_status(fast, latency_ms=0.0)
            self.get_logger().info(f"[LLM] mode=STOP done=true (0 ms): {fast['reason']}")
            return

        with self._lock:
            self._user_command = cmd
            self._command_ts = time.monotonic()
            self._next_target_check_ts = 0.0
            self._active_mission = True
            self._nav_active = False
            self._follower.reset()
            self._approach.reset()
            self._approach_cooldown_until = 0.0
            self._approach_blocked_pos = None
            self._searched_areas.clear()
        self.get_logger().info(f"[LLM] New mission: '{cmd}'")
        self._wake_event.set()

    def _on_affordances(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            if isinstance(parsed, dict):
                with self._lock:
                    self._affordances = parsed
        except json.JSONDecodeError:
            return

    def _on_scene_objects(self, msg: String) -> None:
        try:
            parsed = json.loads(msg.data)
            objs = parsed.get("objects", []) if isinstance(parsed, dict) else []
            if not isinstance(objs, list):
                return
            now = time.monotonic()
            spotted_msg = ""
            with self._lock:
                self._obj_memory.update(objs, now)
                if self._active_mission and self._user_command:
                    best_match = None
                    best_dist = float("inf")
                    for obj in objs:
                        lbl = str(obj.get("label", "")).strip()
                        if not lbl or not object_matches_command(lbl, self._user_command):
                            continue
                        pos = obj.get("pos_odom")
                        if not (isinstance(pos, (list, tuple)) and len(pos) == 3):
                            continue
                        dist_m = float(obj.get("dist_m", 99.0))
                        if dist_m < best_dist:
                            best_dist = dist_m
                            best_match = (lbl, dist_m, float(obj.get("bearing_deg", 0.0)), (float(pos[0]), float(pos[1]), float(pos[2])))
                    if best_match is not None:
                        lbl, dist_m, bearing_deg, pos_tup = best_match
                        status_payload: Optional[Dict[str, Any]] = None
                        allow_approach = True
                        if not self._approach.active:
                            near_info = (
                                self._map.nearest_spot_info(*pos_tup) if self._map.nodes else None
                            )
                            elevated_route = should_route_via_map_to_target(
                                pos_tup,
                                (self._x, self._y, self._base_z),
                                near_info["z"] if near_info is not None else None,
                                dist_m,
                            )
                            if elevated_route and near_info is not None:
                                allow_approach = False
                                tgt_spot = str(near_info["spot"])
                                if not (
                                    self._nav_active and self._follower.target_spot == tgt_spot
                                ):
                                    if self._follower.set_target(
                                        tgt_spot,
                                        self._x,
                                        self._y,
                                        self._base_z,
                                        scan_on_arrive=True,
                                    ):
                                        self._nav_active = True
                                        spotted_msg = (
                                            f"Spotted elevated '{lbl}' at {dist_m:.2f}m -> "
                                            f"routing via map to '{tgt_spot}'"
                                        )
                                        status_payload = {
                                            "mode": "GOTO_SPOT",
                                            "target": tgt_spot,
                                            "scan": True,
                                            "done": False,
                                            "reason": spotted_msg,
                                        }
                            elif (
                                now < self._approach_cooldown_until
                                and dist_m > 1.10
                                and self._approach_blocked_pos is not None
                            ):
                                bx, by, bz = self._approach_blocked_pos
                                if (
                                    math.hypot(self._x - bx, self._y - by) < 1.8
                                    and abs(self._base_z - bz) < 0.25
                                ):
                                    allow_approach = False
                        if allow_approach and (
                            self._approach.active or (not self._nav_active) or dist_m <= 4.0
                        ):
                            newly = self._approach.start_or_update(
                                lbl, dist_m, bearing_deg, pos_tup, now
                            )
                            if newly:
                                self._nav_active = False
                                self._follower.reset()
                                spotted_msg = f"Spotted '{lbl}' at {dist_m:.2f}m -> approaching!"
                                status_payload = {
                                    "mode": "MOVE_DIR",
                                    "target": "",
                                    "scan": False,
                                    "done": False,
                                    "reason": spotted_msg,
                                }
            if spotted_msg:
                self._publish_status(
                    status_payload
                    if status_payload is not None
                    else {
                        "mode": "MOVE_DIR",
                        "target": "",
                        "scan": False,
                        "done": False,
                        "reason": spotted_msg,
                    }
                )
                self.get_logger().info(f"[VISION] {spotted_msg}")
        except json.JSONDecodeError:
            return

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        with self._lock:
            self._x = float(p.x)
            self._y = float(p.y)
            self._base_z = float(p.z)
            self._yaw = yaw

    def _planning_loop(self) -> None:
        period_s = 1.0 / self._plan_rate_hz
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=period_s)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                if not self._active_mission or not self._user_command:
                    continue
                cmd = self._user_command
                cmd_ts = self._command_ts
                x, y, base_z = self._x, self._y, self._base_z
                aff = dict(self._affordances)
                cur_intent = dict(self._current_intent)
                now = time.monotonic()
                objs = self._obj_memory.get_recent(now)
                target_visible = any(object_matches_command(o["label"], cmd) for o in objs)

                # Never let slow LLM queries interrupt an active closed-loop visual approach
                if self._approach.active:
                    continue

                # Commit calmly to active GOTO_SPOT route/scan — do NOT re-query LLM every 1 s
                # unless a target-matching object appears on the live camera (cooldown-gated).
                if self._nav_active and not (target_visible and now >= self._next_target_check_ts):
                    continue

                all_spots = [s["spot"] for s in self._map.list_spots()]
                searched = sorted(self._searched_areas)
                unvisited_raw = [s for s in all_spots if s not in self._searched_areas]
                ranked_unv = self._map.rank_spots_by_distance(x, y, base_z, unvisited_raw)
                unvisited_fmt = [
                    f"{sp} ({dist:.0f}m, {fl})" if math.isfinite(dist) else f"{sp} ({fl})"
                    for sp, dist, fl in ranked_unv
                ]
                nearest_area, _ = self._map.nearest_spot_name(x, y, base_z)
                nav_state = self._follower.state_label() if self._nav_active else "idle"

            floor = classify_floor(base_z)
            user_prompt = build_user_prompt(
                user_command=cmd,
                floor=floor,
                base_z=base_z,
                affordances=aff,
                objects=objs,
                current_intent=cur_intent,
                command_age_s=max(0.0, now - cmd_ts),
                nearest_area=nearest_area,
                unvisited_areas=unvisited_fmt,
                searched_areas=searched,
                nav_state=nav_state,
            )

            try:
                raw_reply, lat_ms = self._client.chat_json(SYSTEM_PROMPT, user_prompt)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                self.get_logger().warn(
                    f"Ollama query failed ({exc}). Ensure 'ollama serve' is running."
                )
                self._publish_status(cur_intent, latency_ms=0.0, error=str(exc))
                continue

            local_to_publish = None
            with self._lock:
                if not self._active_mission or self._command_ts != cmd_ts:
                    continue
                intent, ok = validate_llm_intent(
                    raw_reply,
                    fallback_intent=cur_intent,
                    known_spots=all_spots if all_spots else None,
                )
                if not ok:
                    self.get_logger().warn(
                        f"Invalid LLM JSON ignored ({lat_ms:.0f} ms): {raw_reply!r}"
                    )
                    continue

                if not self._nav_active:
                    intent = resolve_search_intent(
                        intent,
                        cmd,
                        self._searched_areas,
                        ranked_unv,
                        target_visible,
                    )

                self._current_intent = dict(intent)
                if intent["done"]:
                    self._active_mission = False
                    self._nav_active = False
                    self._follower.reset()
                    local_to_publish = intent
                elif intent["mode"] == "GOTO_SPOT":
                    tgt = intent["target"]
                    scan = bool(intent.get("scan", True))
                    if self._nav_active:
                        # Lock active route so a woken LLM query cannot flip-flop targets mid-walk
                        self._next_target_check_ts = time.monotonic() + 2.0
                    else:
                        started = self._follower.set_target(
                            tgt, self._x, self._y, self._base_z, scan_on_arrive=scan
                        )
                        if started:
                            self._nav_active = True
                            self.get_logger().info(
                                f"[NAV] Routing via Dijkstra -> '{tgt}' (scan={scan})"
                            )
                        else:
                            self._nav_active = False
                            local_to_publish = {
                                "mode": "EXPLORE",
                                "dx": 0.0,
                                "dy": 0.0,
                                "turn": 0.0,
                                "speed": 0.85,
                            }
                else:
                    # Live camera visual approach or direct motion preempts map navigation!
                    self._nav_active = False
                    self._follower.reset()
                    local_to_publish = intent

            if local_to_publish is not None:
                self._publish_hlc_intent(local_to_publish)
            self._publish_status(intent, latency_ms=lat_ms)

            tgt_suffix = f"->{intent['target']}" if intent.get("target") else ""
            self.get_logger().info(
                f"[LLM] mode={intent['mode']}{tgt_suffix} done={str(intent['done']).lower()} "
                f"({lat_ms:.0f} ms): {intent['reason']}"
            )

    def destroy_node(self) -> bool:
        self._stop_event.set()
        self._wake_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LlmPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
