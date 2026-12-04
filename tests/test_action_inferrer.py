"""Behavior tests for the tap inferrer. Frames are synthetic."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))

from action_inferrer import ActionInferrer
from visualize_inferred_taps import TapVisualizer

SCHEMA = ROOT / "contracts" / "state_schema.json"
W = 96
H = 168
DEMO_W = 192
DEMO_H = 336


@pytest.fixture(scope="module")
def contract():
    data = json.loads(SCHEMA.read_text())
    cards = data["deck_config"]["cards"]
    rows, cols = data["action_spec"]["tactical_grid_shape"]
    cap = float(data["auxiliary_heads"]["enemy_elixir_estimate"]["range"][1])
    return {
        "data": data,
        "cards": cards,
        "by_name": {card["name"]: card for card in cards},
        "rows": int(rows),
        "cols": int(cols),
        "cap": cap,
    }


def paint_frame(
    elixir,
    hand,
    next_id,
    timer_s,
    circles,
    flashes,
    width,
    height,
    rows,
    cols,
    cap,
    hud_shift=(0, 0),
    hide_icon=False,
    cover_cards=False,
):
    frame = np.full((height, width, 3), ActionInferrer.BG, dtype=np.uint8)
    _fill(frame, ActionInferrer.roi_px(ActionInferrer.ARENA, width, height), ActionInferrer.ARENA_COLOR)
    dx, dy = hud_shift
    timer = _shift(ActionInferrer.roi_px(ActionInferrer.TIMER, width, height), dx, dy)
    _fill(frame, timer, ActionInferrer.TIMER_COLOR)
    if timer_s is not None:
        _paint_timer(frame, int(timer_s), dx, dy)
    _paint_elixir(frame, elixir, cap, _shift(ActionInferrer.roi_px(ActionInferrer.ELIXIR_BAR, width, height), dx, dy))
    if not hide_icon:
        _paint_icon(frame, _shift(ActionInferrer.roi_px(ActionInferrer.ELIXIR_ICON, width, height), dx, dy))
    _paint_card(frame, _shift(ActionInferrer.roi_px(ActionInferrer.NEXT, width, height), dx, dy), ActionInferrer.card_color(next_id))
    for rect, card_id in zip(ActionInferrer.hand_rects(width, height), hand):
        _paint_card(frame, _shift(rect, dx, dy), ActionInferrer.card_color(card_id))
    radius = disk_radius(width, height, rows, cols)
    for x, y in circles:
        _disk(frame, x, y, radius, ActionInferrer.CLOCK)
    for x, y in flashes:
        _disk(frame, x, y, radius, ActionInferrer.FLASH)
    if cover_cards:
        tops = [rect[1] for rect in ActionInferrer.hand_rects(width, height)]
        tops.append(ActionInferrer.roi_px(ActionInferrer.NEXT, width, height)[1])
        frame[min(tops) :, :, :] = ActionInferrer.FACECAM
    return frame


def disk_radius(width, height, rows, cols) -> int:
    left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.ARENA, width, height)
    cell_w = (right - left) / cols
    cell_h = (bottom - top) / rows
    return max(2, int(min(cell_w, cell_h) * 0.30))


def write_match(path, frames, fps=2, source="https://example.invalid/match", frame_count=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        Image.fromarray(frame).save(path / f"frame_{index:04d}.png")
    meta = {
        "fps": fps,
        "frame_count": len(frames) if frame_count is None else frame_count,
        "source_url": source,
    }
    (path / "meta.json").write_text(json.dumps(meta))


def run_match(path, frames, schema=None, fps=2, frame_count=None):
    write_match(path, frames, fps=fps, frame_count=frame_count)
    return ActionInferrer.infer_match(path, schema or SCHEMA)


def center(row, col, contract, width=W, height=H):
    return ActionInferrer.cell_center(row, col, width, height, contract["rows"], contract["cols"])


def single_play_frames(
    contract,
    card_name,
    cell,
    kind,
    width=W,
    height=H,
    t0=5,
    n=12,
    speed=1,
    marker_frames=None,
    swap_delay=0,
    elixir_before=9.0,
    elixir_after=None,
    hand_before=None,
    hand_after=None,
    next_before=None,
    next_after=None,
    rows=None,
    cols=None,
    mutate=None,
    draw_timer=True,
):
    by_name = contract["by_name"]
    card = by_name[card_name]
    rows = contract["rows"] if rows is None else rows
    cols = contract["cols"] if cols is None else cols
    if next_before is None:
        next_before = by_name["valkyrie"]["id"] if card_name != "valkyrie" else by_name["knight"]["id"]
    if hand_before is None:
        fillers = [
            other["id"]
            for other in contract["cards"]
            if other["id"] not in (card["id"], next_before)
        ]
        hand_before = [card["id"], fillers[0], fillers[1], fillers[2]]
    if next_after is None:
        next_after = by_name["minions"]["id"] if by_name["minions"]["id"] != card["id"] else by_name["knight"]["id"]
    if hand_after is None:
        hand_after = list(hand_before)
        hand_after[0] = next_before
    if elixir_after is None:
        elixir_after = elixir_before - float(card["cost"])
    if marker_frames is None:
        if kind == "clock":
            marker_frames = {t0 + 1}
        elif kind == "flash":
            marker_frames = {t0 + 1, t0 + 2, t0 + 3}
        else:
            marker_frames = set()
    point = ActionInferrer.cell_center(cell[0], cell[1], width, height, rows, cols)
    frames = []
    for index in range(n):
        state = {
            "elixir": elixir_before if index < t0 else elixir_after,
            "hand": list(hand_before if index < t0 + swap_delay else hand_after),
            "next_id": next_before if index < t0 + swap_delay else next_after,
            "circles": [point] if kind == "clock" and index in marker_frames else [],
            "flashes": [point] if kind == "flash" and index in marker_frames else [],
            "hud_shift": (0, 0),
            "hide_icon": False,
            "cover_cards": False,
            "timer_s": None if not draw_timer else 180 - int(speed) * (index // 2),
        }
        if mutate is not None:
            mutate(index, state)
        frames.append(
            paint_frame(
                elixir=state["elixir"],
                hand=state["hand"],
                next_id=state["next_id"],
                timer_s=state["timer_s"],
                circles=state["circles"],
                flashes=state["flashes"],
                width=width,
                height=height,
                rows=rows,
                cols=cols,
                cap=contract["cap"],
                hud_shift=state["hud_shift"],
                hide_icon=state["hide_icon"],
                cover_cards=state["cover_cards"],
            )
        )
    return frames


def build_scripted(contract, n_plays, width, height):
    cards = sorted(contract["cards"], key=lambda card: card["id"])
    by_id = {card["id"]: card for card in cards}
    ids = [card["id"] for card in cards]
    hand = ids[:4]
    next_id = ids[4]
    queue = ids[5:]
    rows, cols = contract["rows"], contract["cols"]
    t0s = {6 + index * 6 for index in range(n_plays)}
    last = 6 + (n_plays - 1) * 6
    circles_at = {}
    flashes_at = {}
    restore = {}
    elixir = 9.0
    play_index = 0
    frames = []
    for index in range(last + 4):
        if index in restore:
            elixir = restore[index]
        if index in t0s:
            slot = play_index % 4
            card = by_id[hand[slot]]
            spell = bool(card["is_spell"])
            half = rows // 2
            row = play_index % half if spell else half + (play_index % half)
            col = (play_index * 3) % cols
            point = ActionInferrer.cell_center(row, col, width, height, rows, cols)
            elixir = 9.0 - float(card["cost"])
            restore[index + 4] = 9.0
            if spell:
                for delay in (1, 2, 3):
                    flashes_at.setdefault(index + delay, []).append(point)
            else:
                circles_at.setdefault(index + 1, []).append(point)
            hand[slot] = next_id
            queue.append(card["id"])
            next_id = queue.pop(0)
            play_index += 1
        frames.append(
            paint_frame(
                elixir=elixir,
                hand=list(hand),
                next_id=next_id,
                timer_s=180 - index // 2,
                circles=circles_at.get(index, ()),
                flashes=flashes_at.get(index, ()),
                width=width,
                height=height,
                rows=rows,
                cols=cols,
                cap=contract["cap"],
            )
        )
    return frames


def set_bar_columns(frame, n_cols):
    height, width = frame.shape[:2]
    left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.ELIXIR_BAR, width, height)
    frame[top:bottom, left:right] = ActionInferrer.ELIXIR_EMPTY
    frame[top:bottom, left : left + n_cols] = ActionInferrer.ELIXIR_FILL


def bar_width(width, height) -> int:
    left, _top, right, _bottom = ActionInferrer.roi_px(ActionInferrer.ELIXIR_BAR, width, height)
    return right - left


def assert_kept(result, taps):
    assert int(result["accepted"]) == 1, result["reject_reason"].item()
    assert len(result["card_id"]) == taps
    assert result["reject_reason"].item() == ""


def _fill(frame, rect, color):
    height, width = frame.shape[:2]
    left, top, right, bottom = rect
    left = max(0, left)
    top = max(0, top)
    right = min(width, right)
    bottom = min(height, bottom)
    if right > left and bottom > top:
        frame[top:bottom, left:right] = color


def _shift(rect, dx, dy):
    left, top, right, bottom = rect
    return (left + dx, top + dy, right + dx, bottom + dy)


def _paint_card(frame, rect, color):
    left, top, right, bottom = rect
    thickness = 2
    if (right - left) < 2 * thickness + 4 or (bottom - top) < 2 * thickness + 4:
        thickness = 1
    _fill(frame, rect, ActionInferrer.BORDER)
    _fill(frame, (left + thickness, top + thickness, right - thickness, bottom - thickness), color)


def _paint_icon(frame, rect):
    left, top, right, bottom = rect
    cx = (left + right - 1) / 2.0
    cy = (top + bottom - 1) / 2.0
    radius = max(3, min(right - left, bottom - top) // 2 - 1)
    _disk(frame, cx, cy, radius, ActionInferrer.ICON_COLOR)


def _paint_elixir(frame, elixir, cap, rect):
    _fill(frame, rect, ActionInferrer.ELIXIR_EMPTY)
    left, top, right, bottom = rect
    width = max(1, right - left)
    pixels = int(round(max(0.0, min(float(cap), float(elixir))) / float(cap) * width))
    pixels = max(0, min(width, pixels))
    _fill(frame, (left, top, left + pixels, bottom), ActionInferrer.ELIXIR_FILL)


def _paint_timer(frame, total, dx, dy):
    minutes, seconds = divmod(int(total), 60)
    if minutes > 9:
        raise ValueError("timer has more than one minute digit")
    text = f"{minutes}:{seconds:02d}"
    height, width = frame.shape[:2]
    for char, rect in zip(text, ActionInferrer.timer_glyph_rects(width, height)):
        left, top, _right, _bottom, scale = rect
        bits = ActionInferrer.glyphs()[char]
        for gy in range(7):
            for gx in range(5):
                if not bits[gy, gx]:
                    continue
                _fill(
                    frame,
                    (
                        left + dx + gx * scale,
                        top + dy + gy * scale,
                        left + dx + (gx + 1) * scale,
                        top + dy + (gy + 1) * scale,
                    ),
                    ActionInferrer.DIGIT,
                )


def _disk(frame, cx, cy, radius, color):
    height, width = frame.shape[:2]
    limit = radius * radius
    x0 = max(0, int(cx - radius - 1))
    x1 = min(width, int(cx + radius + 2))
    y0 = max(0, int(cy - radius - 1))
    y1 = min(height, int(cy + radius + 2))
    for y in range(y0, y1):
        for x in range(x0, x1):
            if (x - cx) ** 2 + (y - cy) ** 2 <= limit:
                frame[y, x] = color


def _rects(width, height):
    rects = {
        "timer": ActionInferrer.roi_px(ActionInferrer.TIMER, width, height),
        "arena": ActionInferrer.roi_px(ActionInferrer.ARENA, width, height),
        "bar": ActionInferrer.roi_px(ActionInferrer.ELIXIR_BAR, width, height),
        "icon": ActionInferrer.roi_px(ActionInferrer.ELIXIR_ICON, width, height),
        "next": ActionInferrer.roi_px(ActionInferrer.NEXT, width, height),
    }
    for index, rect in enumerate(ActionInferrer.hand_rects(width, height)):
        rects[f"card{index}"] = rect
    return rects


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@pytest.mark.parametrize("width,height", [(W, H), (DEMO_W, DEMO_H)])
def test_layout_rects_are_disjoint(width, height):
    rects = _rects(width, height)
    names = list(rects)
    for rect in rects.values():
        assert rect[2] > rect[0]
        assert rect[3] > rect[1]
        assert rect[0] >= 0 and rect[1] >= 0
        assert rect[2] <= width and rect[3] <= height
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            assert not _overlaps(rects[left_name], rects[right_name]), (left_name, right_name)


@pytest.mark.parametrize("width,height", [(W, H), (DEMO_W, DEMO_H)])
def test_timer_glyphs_sit_inside_the_box(width, height):
    box = ActionInferrer.roi_px(ActionInferrer.TIMER, width, height)
    for left, top, right, bottom, scale in ActionInferrer.timer_glyph_rects(width, height):
        assert scale >= 1
        assert left > box[0] and top > box[1] and right < box[2] and bottom < box[3]


def test_digit_templates_differ():
    glyphs = ActionInferrer.glyphs()
    keys = list(glyphs)
    for glyph in glyphs.values():
        assert glyph.shape == (7, 5)
    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            assert np.any(glyphs[left] != glyphs[right])


@pytest.mark.parametrize("width,height", [(W, H), (DEMO_W, DEMO_H)])
@pytest.mark.parametrize("total", [180, 179, 60, 7, 113])
def test_timer_ocr(width, height, total, contract):
    hand = [card["id"] for card in contract["cards"][:4]]
    frame = paint_frame(
        elixir=9,
        hand=hand,
        next_id=contract["cards"][4]["id"],
        timer_s=total,
        circles=(),
        flashes=(),
        width=width,
        height=height,
        rows=contract["rows"],
        cols=contract["cols"],
        cap=contract["cap"],
    )
    assert ActionInferrer.read_timer(frame) == total


def test_hand_and_elixir_roundtrip(contract):
    by_name = contract["by_name"]
    hand = [by_name[name]["id"] for name in ("knight", "fireball", "giant", "arrows")]
    next_id = by_name["musketeer"]["id"]
    frame = paint_frame(
        elixir=6,
        hand=hand,
        next_id=next_id,
        timer_s=180,
        circles=(),
        flashes=(),
        width=W,
        height=H,
        rows=contract["rows"],
        cols=contract["cols"],
        cap=contract["cap"],
    )
    assert ActionInferrer.read_hand(frame, contract["cards"]) == (hand, next_id)
    assert abs(ActionInferrer.read_elixir(frame, contract["cap"]) - 6.0) < 0.05


def test_grid_corners(contract):
    rows, cols = contract["rows"], contract["cols"]
    left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.ARENA, W, H)
    assert ActionInferrer.snap(left + 0.1, top + 0.1, W, H, rows, cols) == (0, 0)
    assert ActionInferrer.snap(right - 0.1, bottom - 0.1, W, H, rows, cols) == (rows - 1, cols - 1)


def test_card_color_changes_do_not_reject_the_clip(tmp_path, contract):
    ids = [card["id"] for card in sorted(contract["cards"], key=lambda card: card["id"])]
    frames = []
    for index in range(8):
        if index % 2 == 0:
            hand, next_id = ids[:4], ids[4]
        else:
            hand, next_id = ids[4:], ids[0]
        frames.append(
            paint_frame(
                elixir=9,
                hand=hand,
                next_id=next_id,
                timer_s=180 - index // 2,
                circles=(),
                flashes=(),
                width=W,
                height=H,
                rows=contract["rows"],
                cols=contract["cols"],
                cap=contract["cap"],
            )
        )
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_knight_play_snaps_to_the_cell_and_not_the_next_card(tmp_path, contract):
    by_name = contract["by_name"]
    cell = (5, 3)
    frames = single_play_frames(contract, "knight", cell, "clock")
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 1)
    assert int(result["card_id"][0]) == by_name["knight"]["id"]
    assert int(result["card_id"][0]) != by_name["valkyrie"]["id"]
    assert int(result["slot"][0]) == 0
    assert int(result["is_spell"][0]) == int(bool(by_name["knight"]["is_spell"]))
    assert int(result["grid_row"][0]) == cell[0]
    assert int(result["grid_col"][0]) == cell[1]
    assert int(result["evidence_frame"][0]) == 6
    cx, cy = ActionInferrer.cell_center(cell[0], cell[1], W, H, contract["rows"], contract["cols"])
    assert abs(float(result["tap_x"][0]) - cx) <= 2
    assert abs(float(result["tap_y"][0]) - cy) <= 2
    assert int(result["grid_row"][0]) >= contract["rows"] // 2


def test_fireball_flash_on_the_enemy_half(tmp_path, contract):
    by_name = contract["by_name"]
    assert by_name["fireball"]["is_spell"] is True
    cell = (1, 7)
    frames = single_play_frames(contract, "fireball", cell, "flash")
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 1)
    assert int(result["card_id"][0]) == by_name["fireball"]["id"]
    assert int(result["is_spell"][0]) == 1
    assert [int(result["grid_row"][0]), int(result["grid_col"][0])] == list(cell)
    assert int(result["grid_row"][0]) < contract["rows"] // 2


def test_giant_drop_uses_the_schema_cost(tmp_path, contract):
    by_name = contract["by_name"]
    assert float(by_name["giant"]["cost"]) != float(by_name["knight"]["cost"])
    frames = single_play_frames(contract, "giant", (6, 4), "clock")
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 1)
    assert int(result["card_id"][0]) == by_name["giant"]["id"]
    assert int(result["is_spell"][0]) == 0


def test_swap_two_frames_after_the_pre_drop_frame_counts(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (5, 3), "clock", swap_delay=1)
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 1)
    assert int(result["frame_index"][0]) == 5


def test_swap_three_frames_after_the_pre_drop_frame_is_discarded(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (5, 3), "clock", swap_delay=2)
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_troop_marker_after_the_window_is_discarded(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (5, 3), "clock", marker_frames={7})
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_spell_flash_at_1_5s_counts_and_at_2s_does_not(tmp_path, contract):
    kept = single_play_frames(contract, "fireball", (1, 4), "flash", marker_frames={8}, n=14)
    missed = single_play_frames(contract, "fireball", (1, 4), "flash", marker_frames={9}, n=14)
    kept_result = run_match(tmp_path / "kept", kept)
    missed_result = run_match(tmp_path / "missed", missed)
    assert_kept(kept_result, 1)
    assert int(kept_result["evidence_frame"][0]) == 8
    assert_kept(missed_result, 0)


def test_static_circle_is_not_a_deploy(tmp_path, contract):
    point = center(5, 3, contract)

    def mutate(_index, state):
        state["circles"] = [point]

    frames = single_play_frames(contract, "knight", (5, 3), "clock", mutate=mutate)
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_troop_circle_on_the_enemy_half_is_discarded(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (1, 4), "clock")
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_two_deploy_circles_are_discarded(tmp_path, contract):
    points = [center(5, 2, contract), center(6, 9, contract)]

    def mutate(index, state):
        if index == 6:
            state["circles"] = points

    frames = single_play_frames(contract, "knight", (5, 2), "none", mutate=mutate)
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_two_spell_flashes_are_discarded(tmp_path, contract):
    points = [center(1, 2, contract), center(2, 8, contract)]

    def mutate(index, state):
        if index == 6:
            state["flashes"] = points

    frames = single_play_frames(contract, "fireball", (1, 2), "none", mutate=mutate)
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_cost_mismatch_is_discarded(tmp_path, contract):
    by_name = contract["by_name"]
    assert float(by_name["giant"]["cost"]) != float(by_name["knight"]["cost"])
    hand_before = [
        by_name["knight"]["id"],
        by_name["archers"]["id"],
        by_name["giant"]["id"],
        by_name["musketeer"]["id"],
    ]
    hand_after = list(hand_before)
    hand_after[2] = by_name["valkyrie"]["id"]
    frames = single_play_frames(
        contract,
        "knight",
        (5, 3),
        "clock",
        hand_before=hand_before,
        hand_after=hand_after,
        elixir_before=9.0,
        elixir_after=9.0 - float(by_name["knight"]["cost"]),
    )
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_slot_that_is_not_the_next_card_is_discarded(tmp_path, contract):
    by_name = contract["by_name"]
    hand_before = [
        by_name["knight"]["id"],
        by_name["archers"]["id"],
        by_name["giant"]["id"],
        by_name["musketeer"]["id"],
    ]
    hand_after = list(hand_before)
    hand_after[0] = by_name["giant"]["id"]
    frames = single_play_frames(
        contract,
        "knight",
        (5, 3),
        "clock",
        hand_before=hand_before,
        hand_after=hand_after,
        next_before=by_name["valkyrie"]["id"],
    )
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_two_slot_swaps_are_discarded(tmp_path, contract):
    by_name = contract["by_name"]
    assert float(by_name["knight"]["cost"]) == float(by_name["archers"]["cost"])
    hand_before = [
        by_name["knight"]["id"],
        by_name["archers"]["id"],
        by_name["giant"]["id"],
        by_name["musketeer"]["id"],
    ]
    hand_after = list(hand_before)
    hand_after[0] = by_name["valkyrie"]["id"]
    hand_after[1] = by_name["valkyrie"]["id"]
    frames = single_play_frames(
        contract,
        "knight",
        (5, 3),
        "clock",
        hand_before=hand_before,
        hand_after=hand_after,
        next_before=by_name["valkyrie"]["id"],
    )
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 0)


def test_elixir_tolerance_brackets_the_schema_cost(tmp_path, contract):
    by_name = contract["by_name"]
    cost = float(by_name["knight"]["cost"])
    costs = [float(card["cost"]) for card in contract["cards"]]
    width = bar_width(W, H)
    cap = contract["cap"]
    inside = None
    outside = None
    for delta in range(1, width):
        drop = delta / width * cap
        if abs(drop - cost) <= ActionInferrer.ELIXIR_TOLERANCE:
            if inside is None or abs(drop - cost) > inside[0]:
                inside = (abs(drop - cost), delta, drop)
        gap = min(abs(drop - other) for other in costs)
        if gap > ActionInferrer.ELIXIR_TOLERANCE and cost < drop < cost + 1.0:
            if outside is None or drop < outside[2]:
                outside = (gap, delta, drop)
    assert inside is not None and outside is not None
    assert inside[0] > 0.05
    assert outside[0] < 0.5
    base = single_play_frames(contract, "knight", (5, 3), "clock")
    n_before = int(width * 0.9)

    def clipped(delta):
        frames = [frame.copy() for frame in base]
        for index, frame in enumerate(frames):
            set_bar_columns(frame, n_before if index < 5 else n_before - delta)
        return frames

    kept = run_match(tmp_path / "inside", clipped(inside[1]))
    dropped = run_match(tmp_path / "outside", clipped(outside[1]))
    assert_kept(kept, 1)
    assert int(kept["card_id"][0]) == by_name["knight"]["id"]
    assert_kept(dropped, 0)


def test_schema_cost_is_read_from_the_file(tmp_path, contract):
    data = copy.deepcopy(contract["data"])
    for card in data["deck_config"]["cards"]:
        if card["name"] == "knight":
            card["cost"] = 9
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps(data))
    mutated = copy.deepcopy(contract)
    mutated["by_name"]["knight"]["cost"] = 9
    for card in mutated["cards"]:
        if card["name"] == "knight":
            card["cost"] = 9
    frames = single_play_frames(mutated, "knight", (5, 3), "clock")
    result = run_match(tmp_path / "match", frames, schema=schema)
    assert_kept(result, 1)
    assert int(result["card_id"][0]) == contract["by_name"]["knight"]["id"]


def test_schema_is_spell_is_read_from_the_file(tmp_path, contract):
    data = copy.deepcopy(contract["data"])
    for card in data["deck_config"]["cards"]:
        if card["name"] == "knight":
            card["is_spell"] = True
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps(data))
    frames = single_play_frames(contract, "knight", (1, 5), "flash")
    result = run_match(tmp_path / "match", frames, schema=schema)
    assert_kept(result, 1)
    assert int(result["is_spell"][0]) == 1
    assert int(result["grid_row"][0]) == 1


def test_schema_grid_shape_is_read_from_the_file(tmp_path, contract):
    data = copy.deepcopy(contract["data"])
    data["action_spec"]["tactical_grid_shape"] = [4, 4]
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps(data))
    frames = single_play_frames(contract, "knight", (3, 2), "clock", rows=4, cols=4)
    result = run_match(tmp_path / "match", frames, schema=schema)
    assert_kept(result, 1)
    assert int(result["grid_row"][0]) == 3
    assert int(result["grid_col"][0]) == 2


def test_hud_shift_rejects_the_clip_and_drops_the_play(tmp_path, contract):
    tolerance = ActionInferrer.anchor_tolerance(W)
    pad = ActionInferrer.anchor_pad(W)
    dy = int(tolerance) + 2
    assert dy > tolerance
    assert dy <= pad

    def mutate(index, state):
        if index >= 1:
            state["hud_shift"] = (0, -dy)

    frames = single_play_frames(contract, "knight", (5, 3), "clock", mutate=mutate)
    result = run_match(tmp_path / "match", frames)
    assert int(result["accepted"]) == 0
    assert result["reject_reason"].item() == "hud_shift"
    assert len(result["card_id"]) == 0


def test_missing_icon_rejects_the_clip(tmp_path, contract):
    def mutate(index, state):
        if index == 4:
            state["hide_icon"] = True

    frames = single_play_frames(contract, "knight", (5, 3), "clock", mutate=mutate)
    result = run_match(tmp_path / "match", frames)
    assert int(result["accepted"]) == 0
    assert result["reject_reason"].item() == "hud_missing"
    assert len(result["card_id"]) == 0


def test_facecam_on_cards_rejects_the_clip(tmp_path, contract):
    def mutate(index, state):
        if index == 4:
            state["cover_cards"] = True

    frames = single_play_frames(contract, "knight", (5, 3), "clock", mutate=mutate)
    result = run_match(tmp_path / "match", frames)
    assert int(result["accepted"]) == 0
    assert result["reject_reason"].item() == "hud_missing"
    assert len(result["card_id"]) == 0


def test_2x_clock_drops_a_valid_play(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (5, 3), "clock", speed=2)
    result = run_match(tmp_path / "match", frames)
    assert int(result["accepted"]) == 0
    assert result["reject_reason"].item() == "2x_replay"
    assert len(result["card_id"]) == 0


def test_frozen_clock_is_not_realtime(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (5, 3), "clock", speed=0)
    result = run_match(tmp_path / "match", frames)
    assert int(result["accepted"]) == 0
    assert result["reject_reason"].item() == "clock_not_realtime"
    assert len(result["card_id"]) == 0


def test_unreadable_timer_rejects(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (5, 3), "clock", draw_timer=False)
    result = run_match(tmp_path / "match", frames)
    assert int(result["accepted"]) == 0
    assert result["reject_reason"].item() == "clock_unreadable"
    assert len(result["card_id"]) == 0


def test_bad_fps_and_bad_frame_count(tmp_path, contract):
    frames = single_play_frames(contract, "knight", (5, 3), "clock")
    bad_fps = run_match(tmp_path / "fps", frames, fps=4)
    assert bad_fps["reject_reason"].item() == "bad_fps"
    assert len(bad_fps["card_id"]) == 0
    bad_count = run_match(tmp_path / "count", frames, frame_count=99)
    assert bad_count["reject_reason"].item() == "bad_meta"
    assert len(bad_count["card_id"]) == 0


def test_later_play_survives_an_ambiguous_one(tmp_path, contract):
    by_name = contract["by_name"]
    hand = [
        by_name["knight"]["id"],
        by_name["archers"]["id"],
        by_name["giant"]["id"],
        by_name["musketeer"]["id"],
    ]
    hand_after_first = [by_name["valkyrie"]["id"], hand[1], hand[2], hand[3]]
    hand_after_second = [hand_after_first[0], by_name["minions"]["id"], hand[2], hand[3]]
    knight_cost = float(by_name["knight"]["cost"])
    archer_cost = float(by_name["archers"]["cost"])
    first = [center(5, 2, contract), center(6, 9, contract)]
    second = [center(5, 6, contract)]
    frames = []
    for index in range(18):
        if index < 5:
            elixir, hand_now, next_id = 9.0, hand, by_name["valkyrie"]["id"]
        elif index < 11:
            elixir = 9.0 - knight_cost if index < 9 else 9.0
            hand_now, next_id = hand_after_first, by_name["minions"]["id"]
        else:
            elixir = 9.0 - archer_cost
            hand_now, next_id = hand_after_second, by_name["fireball"]["id"]
        circles = []
        if index == 6:
            circles = first
        if index == 12:
            circles = second
        frames.append(
            paint_frame(
                elixir=elixir,
                hand=hand_now,
                next_id=next_id,
                timer_s=180 - index // 2,
                circles=circles,
                flashes=(),
                width=W,
                height=H,
                rows=contract["rows"],
                cols=contract["cols"],
                cap=contract["cap"],
            )
        )
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 1)
    assert int(result["card_id"][0]) == by_name["archers"]["id"]
    assert int(result["frame_index"][0]) == 11


def test_scripted_match_keeps_at_least_20_taps(tmp_path, contract):
    frames = build_scripted(contract, 22, DEMO_W, DEMO_H)
    result = run_match(tmp_path / "match", frames)
    assert_kept(result, 22)
    assert set(int(flag) for flag in result["is_spell"]) == {0, 1}
    rows = contract["rows"]
    for row, spell in zip(result["grid_row"], result["is_spell"]):
        if int(spell) == 0:
            assert int(row) >= rows // 2
        assert 0 <= int(row) < rows


def test_cli_writes_npz(tmp_path, contract):
    match = tmp_path / "match"
    out = tmp_path / "taps.npz"
    frames = single_play_frames(contract, "knight", (5, 3), "clock")
    write_match(match, frames)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "data" / "action_inferrer.py"), "--input", str(match), "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "accepted=1" in proc.stdout
    loaded = np.load(out)
    assert int(loaded["accepted"]) == 1
    assert int(loaded["card_id"][0]) == contract["by_name"]["knight"]["id"]


def test_visualizer_draws_a_red_crosshair(tmp_path, contract):
    match = tmp_path / "match"
    npz = tmp_path / "taps.npz"
    frames = single_play_frames(contract, "knight", (5, 3), "clock")
    result = run_match(match, frames)
    ActionInferrer.save_npz(result, npz)
    out = tmp_path / "viz"
    code = TapVisualizer.main(["--samples", "20", "--npz", str(npz), "--out-dir", str(out), "--seed", "0"])
    assert code == 0
    images = sorted(out.glob("sample_*.png"))
    assert len(images) == 1
    image = np.array(Image.open(images[0]).convert("RGB"))
    x = int(round(float(result["tap_x"][0])))
    y = int(round(float(result["tap_y"][0])))
    assert tuple(image[y, x]) == (255, 0, 0)
    assert tuple(image[y, x + 5]) == (255, 0, 0)
    assert tuple(image[y + 5, x]) == (255, 0, 0)


def test_visualizer_sample_count_follows_the_seed(tmp_path, contract):
    match = tmp_path / "match"
    npz = tmp_path / "taps.npz"
    frames = build_scripted(contract, 4, W, H)
    result = run_match(match, frames)
    assert_kept(result, 4)
    ActionInferrer.save_npz(result, npz)

    def grab(seed, dest):
        TapVisualizer.export(npz, dest, samples=2, seed=seed)
        return [path.read_bytes() for path in sorted(dest.glob("sample_*.png"))]

    first = grab(0, tmp_path / "a")
    second = grab(0, tmp_path / "b")
    third = grab(1, tmp_path / "c")
    assert len(first) == 2
    assert first == second
    assert first != third


def test_visualizer_writes_nothing_for_a_rejected_clip(tmp_path, contract):
    match = tmp_path / "match"
    npz = tmp_path / "taps.npz"
    frames = single_play_frames(contract, "knight", (5, 3), "clock", speed=2)
    result = run_match(match, frames)
    ActionInferrer.save_npz(result, npz)
    out = tmp_path / "viz"
    paths = TapVisualizer.export(npz, out, samples=20)
    assert paths == []
    assert list(out.glob("sample_*.png")) == []


def test_missing_match_folder_exits_nonzero(tmp_path):
    code = ActionInferrer.main(["--input", str(tmp_path / "missing"), "--out", str(tmp_path / "t.npz")])
    assert code == 2
