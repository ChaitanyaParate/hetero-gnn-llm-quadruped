"""Interactive manual-teleop breadcrumb & room-area recorder (ZERO object labels)."""

from __future__ import annotations

import os
import threading
from typing import List, Optional

import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from .semantic_map import DEFAULT_MAP_PATH, SemanticTopologicalMap, classify_floor


def build_map_markers(
    topo_map: SemanticTopologicalMap,
    stamp,
    frame_id: str = "odom",
    active_path: Optional[List[int]] = None,
) -> MarkerArray:
    """Build RViz2 MarkerArray for nodes, hallway/stair edges, spots & optional active path."""
    arr = MarkerArray()

    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)

    if not topo_map.nodes:
        return arr

    # 1. Breadcrumb node spheres
    nodes_m = Marker()
    nodes_m.header.stamp = stamp
    nodes_m.header.frame_id = frame_id
    nodes_m.ns = "topo_nodes"
    nodes_m.id = 0
    nodes_m.type = Marker.SPHERE_LIST
    nodes_m.action = Marker.ADD
    nodes_m.scale.x = 0.22
    nodes_m.scale.y = 0.22
    nodes_m.scale.z = 0.22
    nodes_m.pose.orientation.w = 1.0

    for n in topo_map.nodes:
        p = Point()
        p.x = float(n["x"])
        p.y = float(n["y"])
        p.z = float(n["z"]) - 0.35
        nodes_m.points.append(p)
        c = ColorRGBA()
        if n.get("spot"):
            c.r, c.g, c.b, c.a = 0.20, 0.92, 0.40, 0.95
        elif n.get("is_stair"):
            c.r, c.g, c.b, c.a = 0.98, 0.60, 0.15, 0.90
        else:
            c.r, c.g, c.b, c.a = 0.35, 0.72, 0.95, 0.75
        nodes_m.colors.append(c)
    arr.markers.append(nodes_m)

    # 2. Edges (steel-blue hallways, orange stairs)
    edges_m = Marker()
    edges_m.header.stamp = stamp
    edges_m.header.frame_id = frame_id
    edges_m.ns = "topo_edges"
    edges_m.id = 1
    edges_m.type = Marker.LINE_LIST
    edges_m.action = Marker.ADD
    edges_m.scale.x = 0.05
    edges_m.pose.orientation.w = 1.0

    for e in topo_map.edges:
        nu = topo_map.nodes[int(e["u"])]
        nv = topo_map.nodes[int(e["v"])]
        p0 = Point(x=float(nu["x"]), y=float(nu["y"]), z=float(nu["z"]) - 0.35)
        p1 = Point(x=float(nv["x"]), y=float(nv["y"]), z=float(nv["z"]) - 0.35)
        c = ColorRGBA()
        if e.get("is_stair"):
            c.r, c.g, c.b, c.a = 0.98, 0.55, 0.12, 0.90
        else:
            c.r, c.g, c.b, c.a = 0.35, 0.68, 0.95, 0.70
        edges_m.points.extend([p0, p1])
        edges_m.colors.extend([c, c])
    arr.markers.append(edges_m)

    # 3. Active Dijkstra route highlight (yellow)
    if active_path and len(active_path) >= 2:
        path_m = Marker()
        path_m.header.stamp = stamp
        path_m.header.frame_id = frame_id
        path_m.ns = "topo_active_path"
        path_m.id = 2
        path_m.type = Marker.LINE_STRIP
        path_m.action = Marker.ADD
        path_m.scale.x = 0.10
        path_m.color.r, path_m.color.g, path_m.color.b, path_m.color.a = 1.0, 0.88, 0.15, 0.95
        path_m.pose.orientation.w = 1.0
        for nid in active_path:
            n = topo_map.nodes[nid]
            path_m.points.append(Point(x=float(n["x"]), y=float(n["y"]), z=float(n["z"]) - 0.25))
        arr.markers.append(path_m)

    # 4. Floating text labels for named areas
    mid = 10
    for n in topo_map.nodes:
        spot = str(n.get("spot", ""))
        if not spot:
            continue
        tm = Marker()
        tm.header.stamp = stamp
        tm.header.frame_id = frame_id
        tm.ns = "topo_labels"
        tm.id = mid
        mid += 1
        tm.type = Marker.TEXT_VIEW_FACING
        tm.action = Marker.ADD
        tm.pose.position.x = float(n["x"])
        tm.pose.position.y = float(n["y"])
        tm.pose.position.z = float(n["z"]) + 0.35
        tm.pose.orientation.w = 1.0
        tm.scale.z = 0.42
        tm.color.r, tm.color.g, tm.color.b, tm.color.a = 0.95, 0.97, 1.0, 0.98
        tm.text = spot
        arr.markers.append(tm)

    return arr


class MapRecorderNode(Node):
    """Records connected /odom breadcrumbs & user-tagged room names (no object labels)."""

    def __init__(self) -> None:
        super().__init__("map_recorder")
        self.map_path = str(self.declare_parameter("map_path", DEFAULT_MAP_PATH).value)
        self._lock = threading.Lock()
        self._has_odom = False
        self._x = 0.0
        self._y = 0.0
        self._z = 0.56

        if os.path.exists(self.map_path):
            self._map = SemanticTopologicalMap.load(self.map_path)
            self.get_logger().info(
                f"Loaded existing map: {len(self._map.nodes)} nodes, {len(self._map.edges)} edges, "
                f"{len(self._map.list_spots())} spots from {self.map_path}"
            )
        else:
            self._map = SemanticTopologicalMap()
            self.get_logger().info(f"Starting fresh map -> {self.map_path}")

        self._marker_pub = self.create_publisher(MarkerArray, "/semantic_map/markers", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        self.create_timer(0.5, self._publish_markers)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        with self._lock:
            self._x = float(p.x)
            self._y = float(p.y)
            self._z = float(p.z)
            self._has_odom = True
            self._map.add_pose(self._x, self._y, self._z)

    def _publish_markers(self) -> None:
        with self._lock:
            arr = build_map_markers(self._map, self.get_clock().now().to_msg())
        self._marker_pub.publish(arr)

    def tag_current(self, name: str) -> str:
        with self._lock:
            if not self._has_odom:
                return "Waiting for /odom..."
            spot, nid = self._map.tag_spot(name, self._x, self._y, self._z)
            self._map.save(self.map_path)
            fl = classify_floor(self._z)
            return (
                f"Tagged '{spot}' -> node #{nid} at "
                f"({self._x:.2f}, {self._y:.2f}, {self._z:.2f}) [{fl}] [auto-saved]"
            )

    def untag(self, name: str) -> str:
        with self._lock:
            ok = self._map.untag_spot(name)
            if ok:
                self._map.save(self.map_path)
                return f"Untagged '{name}' [auto-saved]"
            return f"Spot '{name}' not found"

    def summary(self) -> str:
        with self._lock:
            fl = classify_floor(self._z) if self._has_odom else "no_odom"
            lines = [
                f"Pose: ({self._x:.2f}, {self._y:.2f}, {self._z:.2f}) [{fl}] | "
                f"Nodes={len(self._map.nodes)} Edges={len(self._map.edges)}"
            ]
            spots = self._map.list_spots()
            if not spots:
                lines.append("Spots: (none tagged yet)")
            else:
                for s in spots:
                    lines.append(
                        f"  - {s['spot']:<22} node={s['node_id']:3d} [{s['floor']}] "
                        f"({s['x']:.2f}, {s['y']:.2f}, {s['z']:.2f})"
                    )
            return "\n".join(lines)

    def save(self) -> str:
        with self._lock:
            self._map.save(self.map_path)
            return (
                f"Saved {len(self._map.nodes)} nodes, {len(self._map.edges)} edges, "
                f"{len(self._map.list_spots())} spots -> {self.map_path}"
            )

    def clear(self) -> str:
        with self._lock:
            self._map.clear()
            return "Cleared map in memory."


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MapRecorderNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print("Morpho-V2 Semantic Map Recorder (zero object labels!).")
    print("Drive ANYmal-C with WASD in the MuJoCo viewer. Commands:")
    print("  tag <area_name>    (e.g. tag living_room, tag main_stairs, tag upstairs_north)")
    print("  untag <area_name>")
    print("  list               (show nodes, edges & tagged areas)")
    print("  save               (write apartment_map.json now)")
    print("  clear              (reset map)")
    print("  quit / exit        (save & quit)")

    try:
        while rclpy.ok():
            try:
                raw = input("Map > ").strip()
            except EOFError:
                break
            if not raw:
                continue
            parts = raw.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in {"quit", "exit"}:
                if len(node._map.nodes) > 0:
                    print(node.save())
                break
            if cmd == "tag" and arg:
                try:
                    print(node.tag_current(arg))
                except ValueError as exc:
                    print(f"Error: {exc}")
            elif cmd == "untag" and arg:
                print(node.untag(arg))
            elif cmd == "list":
                print(node.summary())
            elif cmd == "save":
                print(node.save())
            elif cmd == "clear":
                print(node.clear())
            else:
                print("Commands: tag <name> | untag <name> | list | save | clear | quit")
    except KeyboardInterrupt:
        if len(node._map.nodes) > 0:
            print(f"\n{node.save()}")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
