"""Pure-stdlib Semantic Topological Map (area names only — ZERO pre-labeled objects).

Supports:
  - Automatic breadcrumb graph recording from /odom teleop drives
  - Named room/area tagging (no object labels stored)
  - Dijkstra shortest-path routing across hallways and staircases
  - Local body-frame TopologicalFollower emitting MOVE_DIR / TURN / STOP intents
    plus automatic 360-degree camera scan upon arrival when searching for objects
"""

from __future__ import annotations

import heapq
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MAP_PATH = os.environ.get(
    "MORPHO_MAP_PATH",
    "/wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/"
    "morpho_v2/maps/apartment_map.json",
)


def classify_floor(base_z: float) -> str:
    """Map ANYmal-C world base height (m) to semantic floor label.

    In demo_apartment.xml:
      - downstairs floor:          base_z ~ 0.56 m
      - blue pyramid / pit / deck: base_z ~ 0.80 - 1.04 m (NOT 2nd floor!)
      - 8-step stairs upper half:  base_z ~ 1.18 - 1.52 m
      - upstairs 2nd floor:        base_z ~ 1.66 m
    """
    if base_z < 0.78:
        return "downstairs"
    if base_z < 1.18:
        return "downstairs_low_platform"
    if base_z < 1.52:
        return "climbing_to_2nd_floor"
    return "upstairs"


def sanitize_spot_name(name: str) -> str:
    """Normalize a user-provided room/area tag into a safe lowercase identifier."""
    cleaned = name.strip().lower().replace("-", "_").replace(" ", "_")
    cleaned = re.sub(r"[^a-z0-9_]+", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class SemanticTopologicalMap:
    """Undirected breadcrumb graph of rooms, hallways & stairs (zero object labels)."""

    def __init__(self) -> None:
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self._adj: Dict[int, List[Tuple[int, float, bool]]] = {}
        self._last_node_id: Optional[int] = None

    def clear(self) -> None:
        self.nodes.clear()
        self.edges.clear()
        self._adj.clear()
        self._last_node_id = None

    def _rebuild_adj(self) -> None:
        self._adj = {int(n["id"]): [] for n in self.nodes}
        for e in self.edges:
            u = int(e["u"])
            v = int(e["v"])
            cost = float(e["cost"])
            is_st = bool(e.get("is_stair", False))
            if u in self._adj and v in self._adj:
                self._adj[u].append((v, cost, is_st))
                self._adj[v].append((u, cost, is_st))

    def _has_edge(self, u: int, v: int) -> bool:
        for nb, _, _ in self._adj.get(u, []):
            if nb == v:
                return True
        return False

    def _add_edge(self, u: int, v: int, is_stair: bool) -> None:
        if u == v or self._has_edge(u, v):
            return
        nu = self.nodes[u]
        nv = self.nodes[v]
        dx = float(nv["x"]) - float(nu["x"])
        dy = float(nv["y"]) - float(nu["y"])
        dz = float(nv["z"]) - float(nu["z"])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        edge = {
            "u": u,
            "v": v,
            "cost": round(dist, 3),
            "is_stair": bool(is_stair),
        }
        self.edges.append(edge)
        self._adj.setdefault(u, []).append((v, edge["cost"], edge["is_stair"]))
        self._adj.setdefault(v, []).append((u, edge["cost"], edge["is_stair"]))

    def _append_node(self, x: float, y: float, z: float, spot: str = "") -> int:
        nid = len(self.nodes)
        floor = classify_floor(z)
        node = {
            "id": nid,
            "x": round(float(x), 3),
            "y": round(float(y), 3),
            "z": round(float(z), 3),
            "floor": floor,
            "is_stair": floor == "climbing_to_2nd_floor",
            "spot": spot,
        }
        self.nodes.append(node)
        self._adj[nid] = []
        return nid

    def add_pose(
        self,
        x: float,
        y: float,
        z: float,
        min_spacing: float = 1.25,
        loop_dist: float = 1.85,
    ) -> Optional[int]:
        """Drop a breadcrumb node if far enough from the last node and add loop closures."""
        if not self.nodes:
            nid = self._append_node(x, y, z)
            self._last_node_id = nid
            return nid

        last_id = self._last_node_id if self._last_node_id is not None else len(self.nodes) - 1
        last = self.nodes[last_id]
        dx = x - float(last["x"])
        dy = y - float(last["y"])
        dz = z - float(last["z"])
        dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        if dist_3d < min_spacing and abs(dz) < 0.20:
            return None

        # Guard against MuJoCo respawns/teleports so we never draw a fake edge across the map
        connect_to_last = True
        if dist_3d > 3.5:
            near_id = self.nearest_node(x, y, z)
            if near_id is not None:
                cand = self.nodes[near_id]
                if math.hypot(x - float(cand["x"]), y - float(cand["y"])) <= 2.0 and abs(
                    z - float(cand["z"])
                ) <= 0.35:
                    self._last_node_id = near_id
                    return None
            connect_to_last = False

        nid = self._append_node(x, y, z)
        new_node = self.nodes[nid]
        if connect_to_last:
            edge_is_stair = (
                abs(dz) >= 0.16
                or last["floor"] == "climbing_to_2nd_floor"
                or new_node["floor"] == "climbing_to_2nd_floor"
            )
            if edge_is_stair:
                new_node["is_stair"] = True
            self._add_edge(last_id, nid, is_stair=edge_is_stair)

        # Connect nearby nodes on the same floor to close hallway loops
        for other in self.nodes[:-1]:
            oid = int(other["id"])
            if connect_to_last and oid == last_id:
                continue
            odx = x - float(other["x"])
            ody = y - float(other["y"])
            odz = z - float(other["z"])
            if math.hypot(odx, ody) <= loop_dist and abs(odz) <= 0.30:
                self._add_edge(oid, nid, is_stair=(abs(odz) >= 0.16))

        self._last_node_id = nid
        return nid

    def tag_spot(self, name: str, x: float, y: float, z: float) -> Tuple[str, int]:
        """Assign a unique room/area name near (x, y, z)."""
        spot = sanitize_spot_name(name)
        if not spot:
            raise ValueError("Spot name cannot be empty.")

        for n in self.nodes:
            if n.get("spot") == spot:
                n["spot"] = ""

        nid = self.nearest_node(x, y, z)
        use_existing = False
        if nid is not None:
            cand = self.nodes[nid]
            d2 = math.hypot(x - float(cand["x"]), y - float(cand["y"]))
            dz = abs(z - float(cand["z"]))
            if d2 <= 1.1 and dz <= 0.35:
                use_existing = True

        if use_existing and nid is not None:
            self.nodes[nid]["spot"] = spot
            self._last_node_id = nid
            return spot, nid

        new_id = self._append_node(x, y, z, spot=spot)
        if nid is not None:
            cand = self.nodes[nid]
            d2 = math.hypot(x - float(cand["x"]), y - float(cand["y"]))
            dz = abs(z - float(cand["z"]))
            if d2 <= 3.5:
                self._add_edge(nid, new_id, is_stair=(dz >= 0.16))
        self._last_node_id = new_id
        return spot, new_id

    def untag_spot(self, name: str) -> bool:
        spot = sanitize_spot_name(name)
        for n in self.nodes:
            if n.get("spot") == spot:
                n["spot"] = ""
                return True
        return False

    def list_spots(self) -> List[Dict[str, Any]]:
        spots = [
            {
                "spot": str(n["spot"]),
                "node_id": int(n["id"]),
                "floor": str(n["floor"]),
                "x": float(n["x"]),
                "y": float(n["y"]),
                "z": float(n["z"]),
            }
            for n in self.nodes
            if n.get("spot")
        ]
        spots.sort(key=lambda s: s["spot"])
        return spots

    def find_spot_node(self, spot_name: str) -> Optional[int]:
        key = sanitize_spot_name(spot_name)
        if not key:
            return None
        for n in self.nodes:
            if sanitize_spot_name(str(n.get("spot", ""))) == key:
                return int(n["id"])
        return None

    def nearest_node(self, x: float, y: float, z: float) -> Optional[int]:
        if not self.nodes:
            return None
        best_id = 0
        best_d = float("inf")
        for n in self.nodes:
            dx = x - float(n["x"])
            dy = y - float(n["y"])
            dz = z - float(n["z"])
            d = math.sqrt(dx * dx + dy * dy + (3.0 * dz) * (3.0 * dz))
            if d < best_d:
                best_d = d
                best_id = int(n["id"])
        return best_id

    def nearest_spot_name(self, x: float, y: float, z: float) -> Tuple[str, float]:
        info = self.nearest_spot_info(x, y, z)
        if info is None:
            return "", float("inf")
        return str(info["spot"]), float(info["dist_3d"])

    def nearest_spot_info(self, x: float, y: float, z: float) -> Optional[Dict[str, Any]]:
        best: Optional[Dict[str, Any]] = None
        best_d = float("inf")
        for n in self.nodes:
            sp = str(n.get("spot", ""))
            if not sp:
                continue
            dx = x - float(n["x"])
            dy = y - float(n["y"])
            dz = z - float(n["z"])
            d = math.sqrt(dx * dx + dy * dy + (3.0 * dz) * (3.0 * dz))
            if d < best_d:
                best_d = d
                best = {
                    "spot": sp,
                    "node_id": int(n["id"]),
                    "floor": str(n["floor"]),
                    "x": float(n["x"]),
                    "y": float(n["y"]),
                    "z": float(n["z"]),
                    "dist_3d": d,
                }
        return best

    def is_stair_edge(self, u: int, v: int) -> bool:
        for nb, _, is_st in self._adj.get(u, []):
            if nb == v:
                return is_st
        return False

    def shortest_path(self, start_id: int, goal_id: int) -> List[int]:
        if start_id not in self._adj or goal_id not in self._adj:
            return []
        if start_id == goal_id:
            return [start_id]

        dist: Dict[int, float] = {start_id: 0.0}
        prev: Dict[int, int] = {}
        heap: List[Tuple[float, int]] = [(0.0, start_id)]

        while heap:
            d_cur, u = heapq.heappop(heap)
            if u == goal_id:
                path = [u]
                while u in prev:
                    u = prev[u]
                    path.append(u)
                path.reverse()
                return path
            if d_cur > dist.get(u, float("inf")):
                continue
            for v, cost, _ in self._adj.get(u, []):
                nd = d_cur + cost
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        return []

    def path_distance(self, start_id: int, goal_id: int) -> float:
        path = self.shortest_path(start_id, goal_id)
        if not path:
            return float("inf")
        total = 0.0
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            for nb, cost, _ in self._adj.get(u, []):
                if nb == v:
                    total += cost
                    break
        return total

    def rank_spots_by_distance(
        self,
        x: float,
        y: float,
        z: float,
        spot_names: List[str],
    ) -> List[Tuple[str, float, str]]:
        """Return (spot_name, graph_dist_m, floor) sorted nearest-first."""
        start_id = self.nearest_node(x, y, z)
        ranked: List[Tuple[str, float, str]] = []
        for sp in spot_names:
            gid = self.find_spot_node(sp)
            if gid is None:
                continue
            fl = str(self.nodes[gid]["floor"])
            dist = self.path_distance(start_id, gid) if start_id is not None else float("inf")
            ranked.append((sp, dist, fl))
        ranked.sort(key=lambda item: item[1])
        return ranked

    def save(self, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        payload = {
            "version": 1,
            "nodes": self.nodes,
            "edges": self.edges,
        }
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "SemanticTopologicalMap":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        m = cls()
        m.nodes = list(payload.get("nodes", []))
        m.edges = list(payload.get("edges", []))
        m._rebuild_adj()
        if m.nodes:
            m._last_node_id = int(m.nodes[-1]["id"])
        return m


class TopologicalFollower:
    """Converts Dijkstra breadcrumb paths into body-frame HLC intents + 360-deg area scan."""

    def __init__(self, topo_map: SemanticTopologicalMap) -> None:
        self.map = topo_map
        self.target_spot: str = ""
        self.path_ids: List[int] = []
        self.path_idx: int = 0
        self.scan_on_arrive: bool = False
        self.scanning: bool = False
        self.scan_accum_rad: float = 0.0
        self.scan_start_time: float = 0.0
        self.last_yaw: float = 0.0
        self.best_goal_dist: float = float("inf")
        self.best_path_idx: int = 0
        self.anchor_time: float = 0.0
        self.unblock_until: float = 0.0
        self.was_unblocking: bool = False
        self.stall_count: int = 0
        self.aligning: bool = False

    def reset(self) -> None:
        self.target_spot = ""
        self.path_ids = []
        self.path_idx = 0
        self.scan_on_arrive = False
        self.scanning = False
        self.scan_accum_rad = 0.0
        self.scan_start_time = 0.0
        self.best_goal_dist = float("inf")
        self.best_path_idx = 0
        self.anchor_time = 0.0
        self.unblock_until = 0.0
        self.was_unblocking = False
        self.stall_count = 0
        self.aligning = False

    def set_target(
        self,
        target_spot: str,
        x: float,
        y: float,
        z: float,
        scan_on_arrive: bool = True,
    ) -> bool:
        goal_id = self.map.find_spot_node(target_spot)
        start_id = self.map.nearest_node(x, y, z)
        if goal_id is None or start_id is None:
            self.reset()
            return False
        path = self.map.shortest_path(start_id, goal_id)
        if not path:
            self.reset()
            return False
        self.target_spot = sanitize_spot_name(target_spot)
        self.path_ids = path
        self.path_idx = 1 if len(path) > 1 else 0
        self.scan_on_arrive = bool(scan_on_arrive)
        self.scanning = False
        self.scan_accum_rad = 0.0
        self.scan_start_time = 0.0
        goal_wp = self.map.nodes[path[-1]]
        self.best_goal_dist = math.hypot(float(goal_wp["x"]) - x, float(goal_wp["y"]) - y)
        self.best_path_idx = self.path_idx
        self.anchor_time = time.monotonic()
        self.unblock_until = 0.0
        self.was_unblocking = False
        self.stall_count = 0
        self.aligning = False
        return True

    def state_label(self) -> str:
        if not self.target_spot:
            return "idle"
        if self.was_unblocking:
            return f"unblocking:{self.target_spot}"
        if self.scanning:
            deg = int(round(math.degrees(self.scan_accum_rad)))
            return f"scanning_360:{self.target_spot}({deg}deg)"
        return f"walking_to:{self.target_spot}"

    def step(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        now: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], str]:
        if not self.path_ids:
            return {"mode": "STOP", "dx": 0.0, "dy": 0.0, "turn": 0.0, "speed": 0.0}, "NO_PATH"

        t_now = time.monotonic() if now is None else float(now)

        if self.scanning:
            self.was_unblocking = False
            dyaw = abs(_wrap_pi(yaw - self.last_yaw))
            self.last_yaw = yaw
            self.scan_accum_rad += dyaw
            if self.scan_accum_rad >= 2.0 * math.pi or (t_now - self.scan_start_time) >= 12.0:
                return {
                    "mode": "STOP",
                    "dx": 0.0,
                    "dy": 0.0,
                    "turn": 0.0,
                    "speed": 0.0,
                }, "ARRIVED"
            return {
                "mode": "TURN",
                "dx": 0.0,
                "dy": 0.0,
                "turn": 0.70,
                "speed": 0.70,
            }, "SCANNING"

        # Active EXPLORE escape burst after stalling at a tight corner / rim
        if t_now < self.unblock_until:
            self.was_unblocking = True
            return {
                "mode": "EXPLORE",
                "dx": 0.0,
                "dy": 0.0,
                "turn": 0.0,
                "speed": 0.75,
            }, "UNBLOCKING"

        if self.was_unblocking:
            self.was_unblocking = False
            # Re-route Dijkstra cleanly from new position after escape burst
            goal_id = self.map.find_spot_node(self.target_spot)
            start_id = self.map.nearest_node(x, y, z)
            if goal_id is not None and start_id is not None:
                new_path = self.map.shortest_path(start_id, goal_id)
                if new_path:
                    self.path_ids = new_path
                    self.path_idx = 1 if len(new_path) > 1 else 0
            goal_wp_new = self.map.nodes[self.path_ids[-1]]
            self.best_goal_dist = math.hypot(
                float(goal_wp_new["x"]) - x, float(goal_wp_new["y"]) - y
            )
            self.best_path_idx = self.path_idx
            self.anchor_time = t_now

        # Check direct arrival at final goal BEFORE stall logic
        goal_wp = self.map.nodes[self.path_ids[-1]]
        d_goal = math.hypot(float(goal_wp["x"]) - x, float(goal_wp["y"]) - y)
        dz_goal = abs(float(goal_wp["z"]) - z)
        goal_tol = 0.95 if bool(goal_wp.get("is_stair", False)) else 1.35
        if d_goal <= goal_tol and dz_goal <= 0.25:
            self.path_idx = len(self.path_ids) - 1
            if self.scan_on_arrive:
                self.scanning = True
                self.scan_accum_rad = 0.0
                self.scan_start_time = t_now
                self.last_yaw = yaw
                return {
                    "mode": "TURN",
                    "dx": 0.0,
                    "dy": 0.0,
                    "turn": 0.70,
                    "speed": 0.70,
                }, "SCANNING"
            return {"mode": "STOP", "dx": 0.0, "dy": 0.0, "turn": 0.0, "speed": 0.0}, "ARRIVED"

        # Monotonic breadcrumb advancement (1): backward proximity scan from goal
        for i in range(len(self.path_ids) - 1, self.path_idx - 1, -1):
            cand = self.map.nodes[self.path_ids[i]]
            if math.hypot(float(cand["x"]) - x, float(cand["y"]) - y) <= 1.10 and abs(
                float(cand["z"]) - z
            ) <= 0.25:
                self.path_idx = min(i + 1, len(self.path_ids) - 1)
                break

        # Monotonic breadcrumb advancement (2): forward segment projection on same-floor flat segments
        while self.path_idx < len(self.path_ids) - 1:
            a = self.map.nodes[self.path_ids[self.path_idx]]
            b = self.map.nodes[self.path_ids[self.path_idx + 1]]
            if (
                abs(float(a["z"]) - z) > 0.45
                or abs(float(b["z"]) - z) > 0.45
                or self.map.is_stair_edge(int(a["id"]), int(b["id"]))
            ):
                break
            ax, ay = float(a["x"]), float(a["y"])
            bx, by = float(b["x"]), float(b["y"])
            seg_dx = bx - ax
            seg_dy = by - ay
            seg_len2 = seg_dx * seg_dx + seg_dy * seg_dy
            skip = False
            if seg_len2 > 1.0e-4:
                t_proj = ((x - ax) * seg_dx + (y - ay) * seg_dy) / seg_len2
                lat = abs((x - ax) * seg_dy - (y - ay) * seg_dx) / math.sqrt(seg_len2)
                if t_proj >= 0.75 and lat <= 1.6:
                    skip = True
            da = math.hypot(ax - x, ay - y)
            db = math.hypot(bx - x, by - y)
            if db < da and da <= 1.6:
                skip = True
            if skip:
                self.path_idx += 1
            else:
                break

        # Goal-distance stall watchdog (8 s without meaningful progress — immune to spinning in circles)
        if self.best_goal_dist == float("inf"):
            self.best_goal_dist = d_goal
            self.best_path_idx = self.path_idx
            self.anchor_time = t_now
        elif self.path_idx > self.best_path_idx or d_goal <= self.best_goal_dist - 0.40:
            self.best_path_idx = max(self.best_path_idx, self.path_idx)
            self.best_goal_dist = min(self.best_goal_dist, d_goal)
            self.anchor_time = t_now
            self.stall_count = 0
        elif (t_now - self.anchor_time) >= 8.0:
            self.stall_count += 1
            self.anchor_time = t_now
            self.best_goal_dist = d_goal
            if self.stall_count == 1:
                self.unblock_until = t_now + 2.0
                self.was_unblocking = True
                return {
                    "mode": "EXPLORE",
                    "dx": 0.0,
                    "dy": 0.0,
                    "turn": 0.0,
                    "speed": 0.75,
                }, "UNBLOCKING"
            return {
                "mode": "STOP",
                "dx": 0.0,
                "dy": 0.0,
                "turn": 0.0,
                "speed": 0.0,
            }, "STUCK"

        cur_wp = self.map.nodes[self.path_ids[self.path_idx]]
        on_stair_seg = bool(cur_wp.get("is_stair", False))
        if self.path_idx > 0:
            on_stair_seg = on_stair_seg or self.map.is_stair_edge(
                self.path_ids[self.path_idx - 1], self.path_ids[self.path_idx]
            )

        # Pure-pursuit lookahead (1.35 m flat, 1.0 m stairs) without skipping stair transitions
        lookahead_m = 1.0 if on_stair_seg else 1.35
        target_idx = self.path_idx
        while target_idx < len(self.path_ids) - 1:
            cand = self.map.nodes[self.path_ids[target_idx]]
            if math.hypot(float(cand["x"]) - x, float(cand["y"]) - y) >= lookahead_m:
                break
            u_id = self.path_ids[target_idx]
            v_id = self.path_ids[target_idx + 1]
            if self.map.is_stair_edge(u_id, v_id) or (
                bool(self.map.nodes[u_id].get("is_stair", False))
                != bool(self.map.nodes[v_id].get("is_stair", False))
            ):
                break
            target_idx += 1

        wp = self.map.nodes[self.path_ids[target_idx]]
        wx = float(wp["x"]) - x
        wy = float(wp["y"]) - y
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        bx = cy * wx + sy * wy
        by = -sy * wx + cy * wy
        err = math.atan2(by, bx)

        # Wide hysteresis on flat floors (66 deg / 30 deg); tighter on stairs (40 deg / 12 deg)
        # so the robot squares up to the center of the staircase before climbing.
        enter_rad = 0.70 if on_stair_seg else 1.15
        exit_rad = 0.22 if on_stair_seg else 0.52
        abs_err = abs(err)
        if self.aligning:
            if abs_err < exit_rad:
                self.aligning = False
        else:
            if abs_err > enter_rad:
                self.aligning = True

        if self.aligning:
            turn = 0.75 if err > 0.0 else -0.75
            return {"mode": "TURN", "dx": 0.0, "dy": 0.0, "turn": turn, "speed": 0.75}, "MOVING"

        # True normalized body-frame direction vector (hlc_policy_cpp blends smooth yaw guidance)
        norm = math.hypot(bx, by)
        if norm > 1.0e-4:
            dx = bx / norm
            dy = by / norm
        else:
            dx = 1.0
            dy = 0.0
        speed = 0.72 if on_stair_seg else 0.85
        return {
            "mode": "MOVE_DIR",
            "dx": round(dx, 3),
            "dy": round(dy, 3),
            "turn": 0.0,
            "speed": speed,
        }, "MOVING"
