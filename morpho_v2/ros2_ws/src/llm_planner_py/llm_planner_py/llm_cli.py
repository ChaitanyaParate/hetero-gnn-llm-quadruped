"""Interactive terminal CLI for sending natural-language commands to llm_planner_node."""

from __future__ import annotations

import json
import sys
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class LlmCliNode(Node):
    """Publishes typed lines to /user_command and prints live /llm/status replies."""

    def __init__(self) -> None:
        super().__init__("llm_cli")
        self._cmd_pub = self.create_publisher(String, "/user_command", 10)
        self.create_subscription(String, "/llm/status", self._on_status, 10)

    def send_command(self, text: str) -> None:
        msg = String()
        msg.data = text
        self._cmd_pub.publish(msg)

    def _on_status(self, msg: String) -> None:
        try:
            s = json.loads(msg.data)
            err = s.get("error", "")
            if err:
                line = f"[ERR] {err}"
            else:
                mode = s.get("mode", "?")
                tgt = s.get("target", "")
                mode_str = f"{mode}->{tgt}" if tgt else mode
                done = s.get("done", False)
                lat = s.get("latency_ms", 0.0)
                reason = s.get("reason", "")
                line = f"[LLM] mode={mode_str} done={str(done).lower()} ({lat:.0f} ms) — {reason}"
        except json.JSONDecodeError:
            line = f"[LLM] {msg.data}"
        sys.stdout.write(f"\r{line}\nYou > ")
        sys.stdout.flush()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LlmCliNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print("Morpho-V2 LLM CLI ready. Examples:")
    print("  explore downstairs")
    print("  find the stairs and go upstairs")
    print("  find the red box and stop in front of it")
    print("  turn left")
    print("  stop   (instant 0 ms halt)   |   quit / exit")

    try:
        while rclpy.ok():
            try:
                text = input("You > ").strip()
            except EOFError:
                break
            if not text:
                continue
            if text.lower() in {"quit", "exit"}:
                break
            node.send_command(text)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
