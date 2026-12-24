"""Unit tests for llm_planner_py planner_core, SemanticTopologicalMap & TopologicalFollower."""

from __future__ import annotations

import json
import math
import os
import tempfile
from unittest.mock import MagicMock, patch

from llm_planner_py.planner_core import (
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
from llm_planner_py.semantic_map import SemanticTopologicalMap, TopologicalFollower


def test_classify_floor_distinguishes_low_platform() -> None:
    assert classify_floor(0.56) == "downstairs"
    assert classify_floor(0.96) == "downstairs_low_platform"  # Blue pyramid top!
    assert classify_floor(1.30) == "climbing_to_2nd_floor"
    assert classify_floor(1.66) == "upstairs"


def test_object_memory_ttl_fresh_and_sorting() -> None:
    mem = ObjectMemory(memory_s=4.0)
    fresh1 = mem.update(
        [
            {"label": "chair", "dist_m": 4.2, "bearing_deg": 12.0, "score": 0.9},
            {"label": "red_box", "dist_m": 1.8, "bearing_deg": -5.0, "score": 0.85},
        ],
        now=10.0,
    )
    assert set(fresh1) == {"chair", "red_box"}
    fresh2 = mem.update([{"label": "chair", "dist_m": 3.5, "bearing_deg": 8.0, "score": 0.9}], now=11.0)
    assert fresh2 == []
    mem.update([{"label": "plant", "dist_m": 2.5, "bearing_deg": 20.0, "score": 0.8}], now=13.0)

    recent = mem.get_recent(now=15.0)
    assert [o["label"] for o in recent] == ["plant", "chair"]
    assert recent[0]["age_s"] == 2.0


def test_try_fast_command() -> None:
    fast = try_fast_command("STOP!")
    assert fast is not None
    assert fast["mode"] == "STOP"
    assert fast["done"] is True
    assert try_fast_command("find the chair") is None


def test_validate_llm_intent_goto_and_aliases() -> None:
    known = ["living_room", "upstairs_north", "upstairs_south"]

    # Valid GOTO_SPOT with scan=True
    g, ok = validate_llm_intent(
        '{"mode":"GOTO_SPOT","target":"Upstairs North","scan":true,"reason":"Search area"}',
        known_spots=known,
    )
    assert ok is True
    assert g["mode"] == "GOTO_SPOT"
    assert g["target"] == "upstairs_north"
    assert g["scan"] is True

    # Unknown spot falls back safely to EXPLORE
    g_bad, ok = validate_llm_intent(
        '{"mode":"GOTO_SPOT","target":"kitchen_missing","scan":true}',
        known_spots=known,
    )
    assert ok is True
    assert g_bad["mode"] == "EXPLORE"

    # Markdown fence + alias + vector normalization
    raw = '```json\n{"mode":"forward","dx":0,"dy":3,"speed":1.5,"reason":"Move left"}\n```'
    intent, ok = validate_llm_intent(raw)
    assert ok is True
    assert intent["mode"] == "MOVE_DIR"
    assert intent["dx"] == 0.0
    assert intent["dy"] == 1.0
    assert intent["speed"] == 1.0

    # done=True forces STOP
    done_intent, ok = validate_llm_intent('{"mode":"MOVE_DIR","done":true,"reason":"Reached"}')
    assert ok is True
    assert done_intent["mode"] == "STOP"
    assert done_intent["speed"] == 0.0

    # Compact HLC JSON serializer never leaks GOTO_SPOT
    assert json.loads(to_hlc_intent_json(g))["mode"] == "STOP"
    assert set(json.loads(to_hlc_intent_json(intent)).keys()) == {"mode", "dx", "dy", "turn", "speed"}


def test_semantic_map_zero_objects_dijkstra_and_follower_scan() -> None:
    m = SemanticTopologicalMap()
    # Drive downstairs -> up stairs -> upstairs_room
    for x, z in [(0.0, 0.56), (1.5, 0.56), (3.0, 0.56), (4.2, 0.90), (5.2, 1.30), (6.5, 1.66), (8.0, 1.66)]:
        m.add_pose(x, 0.0, z)
    sp0, _ = m.tag_spot("Start Room", 0.0, 0.0, 0.56)
    sp1, _ = m.tag_spot("Upstairs Room", 8.0, 0.0, 1.66)
    assert sp0 == "start_room"
    assert sp1 == "upstairs_room"

    # Save/load round-trip has zero object label fields
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "map.json")
        m.save(path)
        with open(path, "r", encoding="utf-8") as f:
            raw_json = json.load(f)
        assert "objects" not in raw_json
        loaded = SemanticTopologicalMap.load(path)

    s_id = loaded.find_spot_node("start_room")
    g_id = loaded.find_spot_node("upstairs_room")
    assert s_id is not None and g_id is not None
    path_ids = loaded.shortest_path(s_id, g_id)
    assert len(path_ids) >= 5
    assert any(loaded.is_stair_edge(path_ids[i], path_ids[i + 1]) for i in range(len(path_ids) - 1))

    # TopologicalFollower: heading error -> TURN, aligned -> MOVE_DIR, arrived -> 360 SCAN -> ARRIVED
    follower = TopologicalFollower(loaded)
    assert follower.set_target("upstairs_room", 0.0, 0.0, 0.56, scan_on_arrive=True)

    cmd_turn, st = follower.step(0.0, 0.0, 0.56, math.pi)
    assert st == "MOVING" and cmd_turn["mode"] == "TURN"

    # Wide hysteresis: 45 deg (0.79 rad) stays in TURN while aligning; 20 deg (0.35 rad) exits to MOVE_DIR
    cmd_hold, st = follower.step(0.0, 0.0, 0.56, 0.79)
    assert st == "MOVING" and cmd_hold["mode"] == "TURN"
    cmd_fwd, st = follower.step(0.0, 0.0, 0.56, 0.35)
    assert st == "MOVING" and cmd_fwd["mode"] == "MOVE_DIR" and cmd_fwd["dx"] > 0.85 and cmd_fwd["dy"] < 0.0

    # Tighter stair-segment alignment hysteresis: stays in TURN at 0.35 rad (20 deg), exits at 0.15 rad (9 deg)
    follower.set_target("upstairs_room", 3.0, 0.0, 0.56, scan_on_arrive=True)
    cmd_st_enter, st = follower.step(3.0, 0.0, 0.56, 0.80)
    assert st == "MOVING" and cmd_st_enter["mode"] == "TURN"
    cmd_st_hold, st = follower.step(3.0, 0.0, 0.56, 0.35)
    assert st == "MOVING" and cmd_st_hold["mode"] == "TURN"
    cmd_st_exit, st = follower.step(3.0, 0.0, 0.56, 0.15)
    assert st == "MOVING" and cmd_st_exit["mode"] == "MOVE_DIR"

    # Monotonic bypass advancement: passing node 1 moves path_idx past it
    follower.set_target("upstairs_room", 0.0, 0.0, 0.56, scan_on_arrive=True)
    _, st_bp = follower.step(2.6, 0.0, 0.56, 0.0, now=1.0)
    assert st_bp == "MOVING" and follower.path_idx >= 2

    ranked = loaded.rank_spots_by_distance(0.0, 0.0, 0.56, ["upstairs_room", "start_room"])
    assert [r[0] for r in ranked] == ["start_room", "upstairs_room"]

    # Jump to goal -> starts 360-deg camera scan
    cmd_scan, st = follower.step(8.0, 0.0, 1.66, 0.0, now=5.0)
    assert st == "SCANNING" and cmd_scan["mode"] == "TURN"
    yaw = 0.0
    for k in range(12):
        yaw += 0.6
        cmd_scan, st = follower.step(8.0, 0.0, 1.66, yaw, now=5.2 + 0.2 * k)
        if st == "ARRIVED":
            break
    assert st == "ARRIVED" and cmd_scan["mode"] == "STOP"

    # Scan hard timeout (12.0 s): finishes even if yaw never completes 360 deg
    follower.set_target("upstairs_room", 0.0, 0.0, 0.56, scan_on_arrive=True)
    _, st_s0 = follower.step(8.0, 0.0, 1.66, 0.0, now=10.0)
    assert st_s0 == "SCANNING"
    cmd_sto, st_sto = follower.step(8.0, 0.0, 1.66, 0.1, now=22.5)
    assert st_sto == "ARRIVED" and cmd_sto["mode"] == "STOP"

    # Goal-distance stall recovery (8 s): spinning in a 0.8 m circle still triggers UNBLOCKING -> STUCK
    follower.set_target("upstairs_room", 0.0, 0.0, 0.56, scan_on_arrive=True)
    follower.anchor_time = 10.0
    _, st0 = follower.step(0.0, 0.0, 0.56, 0.0, now=10.0)
    assert st0 == "MOVING"
    # Orbit at x=0.0, y=+/-0.8 (keeps d_goal >= 8.0, moving >0.35 m without approaching goal!)
    _, st_orb = follower.step(0.0, 0.8, 0.56, 1.5, now=14.0)
    assert st_orb == "MOVING"
    cmd_ub, st_ub = follower.step(0.0, -0.8, 0.56, -1.5, now=18.5)
    assert st_ub == "UNBLOCKING" and cmd_ub["mode"] == "EXPLORE"
    # During 2 s burst stays UNBLOCKING
    _, st_ub2 = follower.step(0.0, -0.8, 0.56, -1.5, now=19.8)
    assert st_ub2 == "UNBLOCKING"
    # Burst ends -> resumes MOVING
    _, st_mv = follower.step(0.0, -0.8, 0.56, -1.5, now=21.0)
    assert st_mv == "MOVING"
    # Still no goal progress 8 s later -> returns STUCK so planner skips area
    cmd_sk, st_sk = follower.step(0.0, 0.8, 0.56, 1.5, now=29.5)
    assert st_sk == "STUCK" and cmd_sk["mode"] == "STOP"


def test_object_matches_command() -> None:
    assert object_matches_command("blue_box (backpack)", "find the backpack") is True
    assert object_matches_command("blue_box (backpack)", "find the blue box") is True
    assert object_matches_command("red_box", "find the blue box") is False
    assert object_matches_command("red_sphere", "find green sphere") is False
    assert object_matches_command("green_sphere (plant)", "find green sphere") is True
    assert object_matches_command("green_sphere (plant)", "find potted plant") is True
    assert object_matches_command("blue_box (backpack)", "find the chair") is False
    assert object_matches_command("red_pillar", "find the chair") is False


def test_resolve_search_intent_prevents_respin_and_wander() -> None:
    searched = {"downstairs_north_east"}
    ranked_unv = [("downstairs_north_center", 3.2, "downstairs"), ("upstairs_center", 9.0, "upstairs")]

    # Already-searched GOTO_SPOT redirects to nearest unvisited area
    dup = {"mode": "GOTO_SPOT", "target": "downstairs_north_east", "scan": True, "done": False, "reason": "x"}
    out = resolve_search_intent(dup, "find green sphere", searched, ranked_unv, target_visible=False)
    assert out["mode"] == "GOTO_SPOT" and out["target"] == "downstairs_north_center" and out["scan"] is True

    # Empty unvisited list terminates cleanly with STOP done=True
    done_out = resolve_search_intent(dup, "find green sphere", searched, [], target_visible=False)
    assert done_out["mode"] == "STOP" and done_out["done"] is True

    # MOVE_DIR while searching with NO visible target converts to nearest unvisited GOTO_SPOT
    wander = {"mode": "MOVE_DIR", "target": "", "scan": False, "dx": 1.0, "dy": 0.0, "turn": 0.0, "speed": 0.85, "done": False, "reason": "w"}
    redir = resolve_search_intent(wander, "find green sphere", searched, ranked_unv, target_visible=False)
    assert redir["mode"] == "GOTO_SPOT" and redir["target"] == "downstairs_north_center"

    # MOVE_DIR with target_visible=True is preserved for live visual approach
    vis = resolve_search_intent(wander, "find green sphere", searched, ranked_unv, target_visible=True)
    assert vis["mode"] == "MOVE_DIR" and vis["dx"] == 1.0

    # Stray TURN while searching with NO visible target redirects to nearest unvisited GOTO_SPOT
    turn_stray = {"mode": "TURN", "target": "", "scan": False, "dx": 0.0, "dy": 0.0, "turn": 0.7, "speed": 0.75, "done": False, "reason": "t"}
    turn_redir = resolve_search_intent(turn_stray, "find green sphere", searched, ranked_unv, target_visible=False)
    assert turn_redir["mode"] == "GOTO_SPOT" and turn_redir["target"] == "downstairs_north_center"

    # 1-char typo resilience ("fins green sphere" -> treated identically to "find green sphere")
    from llm_planner_py.planner_core import is_search_command
    assert is_search_command("fins green sphere") is True
    assert object_matches_command("green_sphere (plant)", "fins green sphere") is True
    assert object_matches_command("red_box", "fins green sphere") is False
    typo_redir = resolve_search_intent(wander, "fins green sphere", searched, ranked_unv, target_visible=False)
    assert typo_redir["mode"] == "GOTO_SPOT" and typo_redir["target"] == "downstairs_north_center"


def test_build_user_prompt_and_mocked_ollama() -> None:
    prompt = build_user_prompt(
        user_command="find the chair",
        floor="downstairs",
        base_z=0.56,
        affordances={"summary": "clear:[F L] stairs:[none] blocked:no", "blocked": False},
        objects=[{"label": "chair", "dist_m": 2.4, "bearing_deg": -15.0, "age_s": 0.2}],
        current_intent={"mode": "GOTO_SPOT"},
        command_age_s=3.5,
        nearest_area="living_room",
        unvisited_areas=["upstairs_north", "upstairs_south"],
        searched_areas=["west_corner"],
        nav_state="scanning_360:west_corner(180deg)",
    )
    assert "Unvisited_Areas: [upstairs_north, upstairs_south]" in prompt
    assert "Searched_Areas: [west_corner]" in prompt
    assert "chair (dist=2.4m, bearing=-15deg, age=0.2s)" in prompt

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(
        {"message": {"content": '{"mode":"GOTO_SPOT","target":"upstairs_north","scan":true,"reason":"Search"}'}}
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mocked_open:
        client = OllamaClient(base_url="http://localhost:11434", model="qwen2.5:3b", timeout_s=5.0)
        content, lat_ms = client.chat_json(SYSTEM_PROMPT, prompt)
        assert "GOTO_SPOT" in content
        assert lat_ms >= 0.0
        assert mocked_open.called


def test_visual_approach_tracker_turn_move_arrive_and_lost() -> None:
    tr = VisualApproachTracker()
    assert tr.start_or_update("green_sphere (plant)", 3.2, 45.0, (12.6, -5.3, 2.08), now=1.0) is True
    assert tr.active is True

    # Facing away (+90 deg) -> TURN left
    cmd, st = tr.step(9.6, -5.3, 1.66, -1.57, now=1.1)
    assert st == "APPROACHING" and cmd["mode"] == "TURN" and cmd["turn"] > 0.0

    # Hysteresis: 15 deg (0.26 rad) stays in TURN; 5 deg (0.09 rad) exits to MOVE_DIR
    cmd_hold, st = tr.step(9.6, -5.3, 1.66, -0.26, now=1.2)
    assert st == "APPROACHING" and cmd_hold["mode"] == "TURN"
    cmd_mv, st = tr.step(9.6, -5.3, 1.66, -0.09, now=1.3)
    assert st == "APPROACHING" and cmd_mv["mode"] == "MOVE_DIR" and cmd_mv["dx"] > 0.95

    # Elevated object (dz > 0.25) arrives cleanly at dist <= 1.10 m
    _, st_elev_far = tr.step(11.30, -5.3, 1.66, 0.0, now=2.5)
    assert st_elev_far == "APPROACHING"
    cmd_arr, st = tr.step(11.55, -5.3, 1.66, 0.0, now=3.0)
    assert st == "ARRIVED" and cmd_arr["mode"] == "STOP" and cmd_arr["done"] is True

    # Flat object requires dist <= 1.00 m
    tr.reset()
    assert tr.start_or_update("red_box", 2.0, 0.0, (5.0, 0.0, 0.56), now=10.0) is True
    _, st_far = tr.step(3.85, 0.0, 0.56, 0.0, now=10.5)
    assert st_far == "APPROACHING"
    _, st_close = tr.step(4.05, 0.0, 0.56, 0.0, now=11.0)
    assert st_close == "ARRIVED"

    # Stall / blocked behind wall -> LOST after >6s without progress
    tr.reset()
    tr.start_or_update("green_sphere (plant)", 5.0, 0.0, (12.6, -5.3, 2.08), now=20.0)
    _, st_ok = tr.step(7.6, -5.3, 1.66, 0.0, now=20.1)
    assert st_ok == "APPROACHING"
    cmd_lost, st_lost = tr.step(7.6, -5.3, 1.66, 0.0, now=26.5)
    assert st_lost == "LOST" and cmd_lost["mode"] == "STOP" and cmd_lost["done"] is False


def test_elevation_aware_handoff_and_loft_dz_guard() -> None:
    # Elevated target on loft_deck (z=2.08) spotted from upstairs floor (z=1.66) -> route via map
    assert (
        should_route_via_map_to_target((12.6, -5.3, 2.08), (11.4, -2.6, 1.66), 2.03, 2.95) is True
    )
    # Once robot climbs onto loft (z=2.02) -> allow direct visual approach
    assert (
        should_route_via_map_to_target((12.6, -5.3, 2.08), (11.4, -5.3, 2.02), 2.03, 1.20) is False
    )
    assert (
        should_route_via_map_to_target((12.6, -5.3, 2.08), (10.5, -5.3, 2.02), 2.03, 2.10) is False
    )
    # Still on lower floor at 1.77 m -> keep climbing map stairs!
    assert (
        should_route_via_map_to_target((12.6, -5.3, 2.08), (11.4, -4.0, 1.66), 2.03, 1.77) is True
    )
    # Already within tight arrival radius (<= 1.10 m) -> allow direct visual approach
    assert (
        should_route_via_map_to_target((12.6, -5.3, 2.08), (11.6, -5.0, 1.66), 2.03, 1.05) is False
    )
    # Flat floor object or missing spot -> never force elevated map route
    assert (
        should_route_via_map_to_target((5.0, 0.0, 0.56), (2.0, 0.0, 0.56), 0.56, 3.0) is False
    )
    assert (
        should_route_via_map_to_target((12.6, -5.3, 2.08), (11.4, -2.6, 1.66), None, 2.95) is False
    )

    # TopologicalFollower must NOT declare ARRIVED at loft spot (z=2.03) from flat floor (z=1.66)
    m = SemanticTopologicalMap()
    m.add_pose(10.0, -5.3, 1.66)
    m.add_pose(10.7, -5.3, 1.85)
    m.add_pose(11.8, -5.3, 2.03)
    m.tag_spot("loft_top", 11.8, -5.3, 2.03)
    info = m.nearest_spot_info(12.6, -5.3, 2.08)
    assert info is not None and info["spot"] == "loft_top" and abs(info["z"] - 2.03) < 1e-3

    follower = TopologicalFollower(m)
    assert follower.set_target("loft_top", 10.0, -5.3, 1.66, scan_on_arrive=True)
    # Close in XY (0.5 m) to loft_top but still on lower floor (dz=0.37 > 0.25) -> NOT ARRIVED/SCANNING
    _, st_low = follower.step(11.3, -5.3, 1.66, 0.0, now=1.0)
    assert st_low == "MOVING"
    # Same XY on top of loft (dz=0.01 <= 0.25) -> enters SCANNING
    _, st_top = follower.step(11.3, -5.3, 2.02, 0.0, now=1.5)
    assert st_top == "SCANNING"
