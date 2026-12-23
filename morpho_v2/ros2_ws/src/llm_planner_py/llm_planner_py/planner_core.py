"""Pure-stdlib Ollama client, prompt builder, object memory & intent validator."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .semantic_map import classify_floor, sanitize_spot_name

VALID_MODES: Tuple[str, ...] = (
    "STOP",
    "GOTO_SPOT",
    "MOVE_DIR",
    "TURN",
    "CLIMB_STAIRS",
    "EXPLORE",
)

MODE_ALIASES: Dict[str, str] = {
    "IDLE": "STOP",
    "HALT": "STOP",
    "WAIT": "STOP",
    "FREEZE": "STOP",
    "ABORT": "STOP",
    "GOTO": "GOTO_SPOT",
    "GO_TO": "GOTO_SPOT",
    "NAVIGATE": "GOTO_SPOT",
    "SEARCH_AREA": "GOTO_SPOT",
    "VISIT": "GOTO_SPOT",
    "MOVE": "MOVE_DIR",
    "FORWARD": "MOVE_DIR",
    "WALK": "MOVE_DIR",
    "STRAFE": "MOVE_DIR",
    "ROTATE": "TURN",
    "CLIMB": "CLIMB_STAIRS",
    "STAIRS": "CLIMB_STAIRS",
    "GO_UPSTAIRS": "CLIMB_STAIRS",
    "ROAM": "EXPLORE",
    "WANDER": "EXPLORE",
    "SEARCH": "EXPLORE",
}

DEFAULT_STOP_INTENT: Dict[str, Any] = {
    "mode": "STOP",
    "target": "",
    "scan": False,
    "dx": 0.0,
    "dy": 0.0,
    "turn": 0.0,
    "speed": 0.0,
    "done": True,
    "reason": "Idle stop",
}

SYSTEM_PROMPT = (
    "You are the high-level planner for ANYmal-C, a quadruped robot dog inside a two-story apartment.\n"
    "The topological map ONLY stores area/room names (ZERO pre-labeled objects).\n"
    "Live camera + YOLOv8 detects objects in real time via Live_Objects.\n"
    "A neural HLC automatically handles obstacle avoidance, wall dodging, and stair safety.\n"
    "NEVER output coordinates. Output ONLY ONE valid JSON object matching:\n"
    '{"mode":"STOP|GOTO_SPOT|MOVE_DIR|TURN|CLIMB_STAIRS|EXPLORE","target":"","scan":false,'
    '"dx":0.0,"dy":0.0,"turn":0.0,"speed":0.85,"done":false,"reason":"<=12 words"}\n'
    "Decision rules (follow in strict priority order):\n"
    "1. LIVE CAMERA MATCH FIRST: If the user asked to find/go to an object AND a matching object\n"
    "   is visible in Live_Objects, DO NOT use GOTO_SPOT — visually approach it right now:\n"
    "   - If |bearing_deg| > 18: mode=TURN (turn=+0.7 if bearing_deg > 0 [left], -0.7 if < 0 [right]).\n"
    "   - If |bearing_deg| <= 18 and dist_m > 1.3: mode=MOVE_DIR, dx=1.0, dy=0.0.\n"
    "   - If dist_m <= 1.3: mode=STOP, done=true.\n"
    "2. AREA-BY-AREA OBJECT SEARCH: If the target object is NOT visible in Live_Objects AND\n"
    "   Unvisited_Areas is non-empty, pick ONE name from Unvisited_Areas and emit:\n"
    '   {"mode":"GOTO_SPOT","target":"<area_name>","scan":true,"done":false}\n'
    "   The robot will walk there along the map and spin 360 deg to inspect with its camera.\n"
    "   NEVER pick an area listed in Searched_Areas unless Unvisited_Areas is empty.\n"
    "   If all areas are searched and object was not found: mode=STOP, done=true.\n"
    "3. GO TO A NAMED PLACE / FLOOR: If the user asked to go to a room/area/floor, emit:\n"
    '   {"mode":"GOTO_SPOT","target":"<area_name>","scan":false,"done":false}.\n'
    "   If already at that target area (or requested floor reached): mode=STOP, done=true.\n"
    "4. DIRECT COMMANDS / NO MAP: For 'go forward/back/left/right', 'turn left/right',\n"
    "   'explore', or 'stop', emit MOVE_DIR, TURN, EXPLORE, or STOP.\n"
    "   NOTE: downstairs_low_platform is a low decorative pyramid/bridge, NOT the 2nd floor."
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_STOP_WORDS = frozenset({"stop", "halt", "freeze", "abort", "cancel", "stop now", "emergency stop"})
_CMD_STOPWORDS = frozenset({
    "find", "the", "a", "an", "go", "to", "look", "for", "search", "upstairs",
    "downstairs", "and", "stop", "in", "front", "of", "it", "area", "room",
    "spot", "robot", "please", "me", "near", "towards", "toward", "check",
    "visit", "locate", "where", "is", "my",
})
_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "plant": ("potted", "plant"),
    "potted": ("plant", "potted"),
    "bag": ("backpack", "pack", "bag"),
    "backpack": ("backpack", "pack", "bag"),
    "pack": ("backpack", "pack", "bag"),
    "box": ("box", "cube"),
    "cube": ("box", "cube"),
    "pillar": ("pillar", "column"),
    "column": ("pillar", "column"),
    "cone": ("cone", "traffic"),
    "sphere": ("sphere", "ball"),
    "ball": ("sphere", "ball"),
}


def object_matches_command(label: str, user_command: str) -> bool:
    """Return True if a live camera/YOLO label matches ALL target keywords in user_command."""
    cmd_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", user_command.lower())
        if tok not in _CMD_STOPWORDS and len(tok) >= 2
    }
    if not cmd_tokens:
        return False
    label_tokens = set(re.findall(r"[a-z0-9]+", label.lower()))
    return all(
        bool((set(_SYNONYMS.get(tok, (tok,))) | {tok}) & label_tokens)
        for tok in cmd_tokens
    )


_SEARCH_VERBS = frozenset({"find", "search", "look", "locate", "where"})


def is_search_command(user_command: str) -> bool:
    """Return True if user_command asks to search/find an object."""
    tokens = set(re.findall(r"[a-z0-9]+", user_command.lower()))
    return bool(tokens & _SEARCH_VERBS)


def resolve_search_intent(
    intent: Dict[str, Any],
    user_command: str,
    searched_areas: set[str] | frozenset[str],
    ranked_unvisited: Sequence[Tuple[str, float, str]],
    target_visible: bool,
) -> Dict[str, Any]:
    """Deterministically prevent re-scanning searched areas or wandering off-map during search."""
    out = dict(intent)

    # Case A: Never re-pick an already-scanned area during an area-by-area search
    if (
        out.get("mode") == "GOTO_SPOT"
        and bool(out.get("scan", False))
        and out.get("target") in searched_areas
    ):
        if ranked_unvisited:
            nxt = ranked_unvisited[0][0]
            out["target"] = nxt
            out["scan"] = True
            out["done"] = False
            out["reason"] = f"Redirected to unvisited {nxt}"
        else:
            out = {
                "mode": "STOP",
                "target": "",
                "scan": False,
                "dx": 0.0,
                "dy": 0.0,
                "turn": 0.0,
                "speed": 0.0,
                "done": True,
                "reason": "Searched all areas; target not found",
            }
        return out

    # Case B: During a search command with no matching object visible, never wander blindly
    if (
        is_search_command(user_command)
        and not target_visible
        and ranked_unvisited
        and out.get("mode") in {"MOVE_DIR", "EXPLORE", "TURN"}
    ):
        nxt = ranked_unvisited[0][0]
        out = {
            "mode": "GOTO_SPOT",
            "target": nxt,
            "scan": True,
            "dx": 0.0,
            "dy": 0.0,
            "turn": 0.0,
            "speed": 0.85,
            "done": False,
            "reason": f"Searching nearest unvisited {nxt}",
        }
    return out


class ObjectMemory:
    """Short-horizon TTL memory over live /scene_objects detections keyed by label."""

    def __init__(self, memory_s: float = 4.0) -> None:
        self.memory_s = max(0.1, float(memory_s))
        self._items: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def update(self, objects: List[Dict[str, Any]], now: float) -> List[str]:
        """Insert live detections and return labels that are newly seen (>2 s gap)."""
        fresh_labels: List[str] = []
        for obj in objects:
            label = str(obj.get("label", "")).strip()
            if not label:
                continue
            prev = self._items.get(label)
            if prev is None or (now - prev[0]) > 2.0:
                fresh_labels.append(label)
            entry: Dict[str, Any] = {
                "label": label,
                "dist_m": round(float(obj.get("dist_m", 99.0)), 2),
                "bearing_deg": round(float(obj.get("bearing_deg", 0.0)), 1),
                "score": round(float(obj.get("score", 0.0)), 2),
            }
            self._items[label] = (now, entry)
        self._prune(now)
        return fresh_labels

    def _prune(self, now: float) -> None:
        cutoff = now - self.memory_s
        stale = [k for k, (ts, _) in self._items.items() if ts < cutoff]
        for k in stale:
            del self._items[k]

    def get_recent(self, now: float, max_items: int = 6) -> List[Dict[str, Any]]:
        self._prune(now)
        ranked = sorted(self._items.values(), key=lambda pair: float(pair[1]["dist_m"]))
        out: List[Dict[str, Any]] = []
        for ts, entry in ranked[:max_items]:
            item = dict(entry)
            item["age_s"] = round(max(0.0, now - ts), 1)
            out.append(item)
        return out


def try_fast_command(user_command: str) -> Optional[Dict[str, Any]]:
    """Zero-latency reflex for emergency / immediate stop commands."""
    normalized = re.sub(r"[^a-z\s]+", "", user_command.lower()).strip()
    if normalized in _STOP_WORDS:
        return {
            "mode": "STOP",
            "target": "",
            "scan": False,
            "dx": 0.0,
            "dy": 0.0,
            "turn": 0.0,
            "speed": 0.0,
            "done": True,
            "reason": "Immediate stop command",
        }
    return None


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    snippet = cleaned[start : end + 1]
    try:
        parsed = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _safe_float(val: Any, default: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def validate_llm_intent(
    raw_text: str,
    fallback_intent: Optional[Dict[str, Any]] = None,
    known_spots: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Parse, normalize, and clamp an LLM JSON intent safely."""
    fallback = dict(fallback_intent) if fallback_intent is not None else dict(DEFAULT_STOP_INTENT)
    parsed = _extract_json_object(raw_text)
    if parsed is None:
        return fallback, False

    raw_mode = str(parsed.get("mode", "")).strip().upper()
    mode = MODE_ALIASES.get(raw_mode, raw_mode)
    if mode not in VALID_MODES:
        return fallback, False

    done = bool(parsed.get("done", False))
    if done:
        mode = "STOP"

    reason = str(parsed.get("reason", "")).strip().replace("\n", " ")[:96]
    if not reason:
        reason = f"Executing {mode}"

    if mode == "STOP":
        return {
            "mode": "STOP",
            "target": "",
            "scan": False,
            "dx": 0.0,
            "dy": 0.0,
            "turn": 0.0,
            "speed": 0.0,
            "done": done,
            "reason": reason,
        }, True

    if mode == "GOTO_SPOT":
        target = sanitize_spot_name(str(parsed.get("target", "")))
        scan = bool(parsed.get("scan", True))
        if known_spots is not None:
            valid_map = {sanitize_spot_name(s): sanitize_spot_name(s) for s in known_spots}
            if target in valid_map:
                target = valid_map[target]
            else:
                target = ""
        if not target:
            # No valid map area matched -> safely fall back to EXPLORE
            return {
                "mode": "EXPLORE",
                "target": "",
                "scan": False,
                "dx": 0.0,
                "dy": 0.0,
                "turn": 0.0,
                "speed": 0.85,
                "done": False,
                "reason": reason,
            }, True
        return {
            "mode": "GOTO_SPOT",
            "target": target,
            "scan": scan,
            "dx": 0.0,
            "dy": 0.0,
            "turn": 0.0,
            "speed": 0.85,
            "done": False,
            "reason": reason,
        }, True

    speed = max(0.3, min(1.0, _safe_float(parsed.get("speed", 0.85), 0.85)))
    dx = 0.0
    dy = 0.0
    turn = 0.0

    if mode == "MOVE_DIR":
        dx = _safe_float(parsed.get("dx", 1.0), 1.0)
        dy = _safe_float(parsed.get("dy", 0.0), 0.0)
        norm = math.hypot(dx, dy)
        if norm > 1.0e-4:
            dx /= norm
            dy /= norm
        else:
            dx, dy = 1.0, 0.0
    elif mode == "TURN":
        turn = max(-1.0, min(1.0, _safe_float(parsed.get("turn", 0.7), 0.7)))
        if abs(turn) < 0.15:
            turn = 0.7 if turn >= 0.0 else -0.7

    return {
        "mode": mode,
        "target": "",
        "scan": False,
        "dx": round(dx, 3),
        "dy": round(dy, 3),
        "turn": round(turn, 3),
        "speed": round(speed, 2),
        "done": False,
        "reason": reason,
    }, True


def to_hlc_intent_json(intent: Dict[str, Any]) -> str:
    """Serialize a local HLC intent into the compact JSON payload expected by hlc_policy_cpp."""
    mode = str(intent.get("mode", "STOP"))
    if mode == "GOTO_SPOT":
        mode = "STOP"
    payload = {
        "mode": mode,
        "dx": float(intent.get("dx", 0.0)),
        "dy": float(intent.get("dy", 0.0)),
        "turn": float(intent.get("turn", 0.0)),
        "speed": float(intent.get("speed", 0.0)),
    }
    return json.dumps(payload, separators=(",", ":"))


def build_user_prompt(
    user_command: str,
    floor: str,
    base_z: float,
    affordances: Dict[str, Any],
    objects: List[Dict[str, Any]],
    current_intent: Dict[str, Any],
    command_age_s: float,
    nearest_area: str = "unknown",
    unvisited_areas: Optional[Sequence[str]] = None,
    searched_areas: Optional[Sequence[str]] = None,
    nav_state: str = "idle",
) -> str:
    """Build a compact structured prompt for low-latency qwen2.5:3b area-search planning."""
    aff_summary = str(affordances.get("summary", "unknown"))
    blocked = bool(affordances.get("blocked", False))
    cur_mode = str(current_intent.get("mode", "STOP"))

    if objects:
        obj_lines = [
            f"{o['label']} (dist={o['dist_m']:.1f}m, bearing={o['bearing_deg']:+.0f}deg, age={o.get('age_s', 0.0):.1f}s)"
            for o in objects
        ]
        obj_str = "; ".join(obj_lines)
    else:
        obj_str = "none visible"

    unv_str = ", ".join(unvisited_areas) if unvisited_areas else "none"
    srch_str = ", ".join(searched_areas) if searched_areas else "none"

    return (
        f"Command: {user_command.strip()}\n"
        f"Elapsed: {command_age_s:.1f}s | Floor: {floor} (base_z={base_z:.2f}m)\n"
        f"Nearest_Area: {nearest_area or 'none'} | Nav_State: {nav_state} | HLC_mode: {cur_mode}\n"
        f"Unvisited_Areas: [{unv_str}]\n"
        f"Searched_Areas: [{srch_str}]\n"
        f"LiDAR: {aff_summary} | blocked={str(blocked).lower()}\n"
        f"Live_Objects: {obj_str}\n"
        "Respond with ONLY the JSON intent object."
    )


class OllamaClient:
    """Minimal stdlib HTTP client for local Ollama `/api/chat` JSON-mode inference."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        timeout_s: float = 8.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)

    def chat_json(self, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        url = f"{self.base_url}/api/chat"
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 120,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw_resp = resp.read().decode("utf-8")
        latency_ms = (time.monotonic() - t0) * 1000.0
        parsed = json.loads(raw_resp)
        content = str(parsed.get("message", {}).get("content", ""))
        return content, latency_ms


__all__ = [
    "DEFAULT_STOP_INTENT",
    "SYSTEM_PROMPT",
    "ObjectMemory",
    "OllamaClient",
    "build_user_prompt",
    "classify_floor",
    "object_matches_command",
    "to_hlc_intent_json",
    "try_fast_command",
    "validate_llm_intent",
]
