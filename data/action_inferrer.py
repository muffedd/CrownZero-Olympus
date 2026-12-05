"""Infer plays from 2 FPS match frames.

Card colors and timer digits use the synthetic pixel layout the tests draw.
Real YouTube frames are not in this repo yet.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image


class ActionInferrer:
    """Three-signal tap marks: elixir drop, hand swap, and a deploy marker."""

    REQUIRED_FPS = 2.0
    ELIXIR_TOLERANCE = 0.2
    CLOCK_STEP_SEC = 1.0
    # Video time after the drop frame. At 2 FPS the troop window is the next frame.
    TROOP_WINDOW_SEC = (0.3, 0.6)
    SPELL_WINDOW_SEC = (0.4, 1.5)
    MIN_BLOB = 8
    MAX_ASPECT = 1.85

    BG = (18, 32, 28)
    ARENA_COLOR = (24, 68, 34)
    TIMER_COLOR = (4, 6, 12)
    DIGIT = (255, 255, 255)
    ELIXIR_FILL = (244, 120, 236)
    ELIXIR_EMPTY = (36, 18, 48)
    ICON_COLOR = (168, 32, 220)
    BORDER = (212, 168, 36)
    CLOCK = (190, 220, 255)
    FLASH = (255, 244, 140)
    FACECAM = (196, 146, 118)

    # Sensor colors for synthetic frames, one per schema card id.
    CARD_COLORS = (
        (210, 48, 48),
        (230, 110, 30),
        (120, 130, 150),
        (36, 170, 56),
        (36, 170, 170),
        (48, 72, 210),
        (200, 48, 170),
        (170, 170, 50),
    )

    TIMER = (0.40, 0.008, 0.985, 0.120)
    ARENA = (0.06, 0.155, 0.94, 0.735)
    ELIXIR_BAR = (0.05, 0.755, 0.78, 0.830)
    ELIXIR_ICON = (0.80, 0.748, 0.97, 0.838)
    NEXT = (0.02, 0.855, 0.145, 0.985)
    SLOT_TOP = 0.855
    SLOT_BOTTOM = 0.985
    SLOT_X0 = 0.165
    SLOT_PITCH = 0.210
    SLOT_W = 0.185

    _FONT = {
        "0": ("11111", "10001", "10001", "10001", "10001", "10001", "11111"),
        "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
        "2": ("11111", "00001", "00001", "11111", "10000", "10000", "11111"),
        "3": ("11111", "00001", "00001", "11111", "00001", "00001", "11111"),
        "4": ("10001", "10001", "10001", "11111", "00001", "00001", "00001"),
        "5": ("11111", "10000", "10000", "11111", "00001", "00001", "11111"),
        "6": ("11111", "10000", "10000", "11111", "10001", "10001", "11111"),
        "7": ("11111", "00001", "00001", "00110", "00100", "01000", "01000"),
        "8": ("11111", "10001", "10001", "11111", "10001", "10001", "11111"),
        "9": ("11111", "10001", "10001", "11111", "00001", "00001", "11111"),
        ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    }
    _GLYPHS = None

    @staticmethod
    def default_schema() -> Path:
        return Path(__file__).resolve().parents[1] / "contracts" / "state_schema.json"

    @staticmethod
    def anchor_tolerance(width: int) -> float:
        return max(2.0, 0.02 * float(width))

    @staticmethod
    def anchor_pad(width: int) -> int:
        return max(8, int(round(0.08 * float(width))))

    @staticmethod
    def glyphs() -> dict:
        if ActionInferrer._GLYPHS is None:
            built = {}
            for char, rows in ActionInferrer._FONT.items():
                built[char] = np.array(
                    [[1 if bit == "1" else 0 for bit in row] for row in rows],
                    dtype=np.uint8,
                )
            ActionInferrer._GLYPHS = built
        return ActionInferrer._GLYPHS

    @staticmethod
    def card_color(card_id: int) -> tuple:
        colors = ActionInferrer.CARD_COLORS
        if card_id < 0 or card_id >= len(colors):
            raise ValueError(f"card id {card_id} is outside the color table")
        return colors[card_id]

    @staticmethod
    def roi_px(box, width: int, height: int) -> tuple:
        x0, y0, x1, y1 = box
        left = max(0, min(width, int(round(x0 * width))))
        top = max(0, min(height, int(round(y0 * height))))
        right = max(0, min(width, int(round(x1 * width))))
        bottom = max(0, min(height, int(round(y1 * height))))
        return left, top, right, bottom

    @staticmethod
    def hand_rects(width: int, height: int) -> list:
        top = int(round(ActionInferrer.SLOT_TOP * height))
        bottom = int(round(ActionInferrer.SLOT_BOTTOM * height))
        rects = []
        for index in range(4):
            x0 = ActionInferrer.SLOT_X0 + index * ActionInferrer.SLOT_PITCH
            left = int(round(x0 * width))
            right = int(round((x0 + ActionInferrer.SLOT_W) * width))
            rects.append((left, top, right, bottom))
        return rects

    @staticmethod
    def timer_glyph_rects(width: int, height: int) -> list:
        left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.TIMER, width, height)
        roi_w = right - left
        roi_h = bottom - top
        scale = min((roi_w - 2) // 23, (roi_h - 2) // 7)
        scale = max(1, int(scale))
        pattern_w = 23 * scale
        pattern_h = 7 * scale
        origin_x = left + max(0, (roi_w - pattern_w) // 2)
        origin_y = top + max(0, (roi_h - pattern_h) // 2)
        rects = []
        for index in range(4):
            glyph_x = origin_x + (index * 6) * scale
            rects.append((glyph_x, origin_y, glyph_x + 5 * scale, origin_y + pattern_h, scale))
        return rects

    @staticmethod
    def cell_center(row: int, col: int, width: int, height: int, rows: int, cols: int):
        left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.ARENA, width, height)
        x = left + (col + 0.5) / cols * (right - left)
        y = top + (row + 0.5) / rows * (bottom - top)
        return float(x), float(y)

    @staticmethod
    def snap(x: float, y: float, width: int, height: int, rows: int, cols: int):
        left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.ARENA, width, height)
        if x < left or y < top or x >= right or y >= bottom:
            return None
        col = int((x - left) / (right - left) * cols)
        row = int((y - top) / (bottom - top) * rows)
        if row < 0 or col < 0 or row >= rows or col >= cols:
            return None
        return row, col

    @staticmethod
    def load_schema(path) -> dict:
        data = json.loads(Path(path).read_text())
        try:
            raw_cards = data["deck_config"]["cards"]
            shape = data["action_spec"]["tactical_grid_shape"]
            cap = float(data["auxiliary_heads"]["enemy_elixir_estimate"]["range"][1])
            rows, cols = int(shape[0]), int(shape[1])
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"schema is missing a field: {exc}") from exc
        if rows < 2 or cols < 1:
            raise ValueError("tactical grid is too small")
        if cap <= 0:
            raise ValueError("elixir cap must be positive")
        if len(raw_cards) != len(ActionInferrer.CARD_COLORS):
            raise ValueError("schema card count does not match the color table")
        cards = []
        for card in raw_cards:
            try:
                cards.append(
                    {
                        "id": int(card["id"]),
                        "name": str(card["name"]),
                        "cost": float(card["cost"]),
                        "is_spell": bool(card["is_spell"]),
                    }
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"schema card is incomplete: {exc}") from exc
        ids = sorted(card["id"] for card in cards)
        if ids != list(range(len(cards))):
            raise ValueError("card ids must be 0 through n-1")
        cards.sort(key=lambda card: card["id"])
        return {"cards": cards, "rows": rows, "cols": cols, "cap": cap}

    @staticmethod
    def load_match(match_dir):
        match_dir = Path(match_dir)
        meta_path = match_dir / "meta.json"
        if not meta_path.is_file():
            return [], {}, "bad_meta"
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            return [], {}, "bad_meta"
        if not isinstance(meta, dict):
            return [], {}, "bad_meta"
        source = meta.get("source_url")
        if not isinstance(source, str) or not source.strip():
            return [], {}, "bad_meta"
        if "frame_count" not in meta or "fps" not in meta:
            return [], {}, "bad_meta"
        try:
            frame_count = int(meta["frame_count"])
            fps = float(meta["fps"])
        except (TypeError, ValueError):
            return [], {}, "bad_meta"
        paths = []
        for pattern in ("*.png", "*.jpg", "*.jpeg"):
            paths.extend(match_dir.glob(pattern))
        paths.sort(key=ActionInferrer._frame_sort_key)
        if frame_count != len(paths) or not paths:
            return [], meta, "bad_meta"
        frames = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            frames.append(np.array(image, dtype=np.uint8))
        shape = frames[0].shape
        if any(frame.shape != shape or frame.ndim != 3 or frame.shape[2] != 3 for frame in frames):
            return [], meta, "bad_meta"
        meta = dict(meta)
        meta["fps"] = fps
        meta["frame_count"] = frame_count
        return frames, meta, None

    @staticmethod
    def _frame_sort_key(path: Path):
        match = re.search(r"(\d+)", path.stem)
        return int(match.group(1)) if match else 0

    @staticmethod
    def infer_match(match_dir, schema_path=None) -> dict:
        match_path = Path(match_dir).resolve()
        frames, meta, error = ActionInferrer.load_match(match_path)
        source = str(meta.get("source_url") or "") if meta else ""
        fps = float(meta.get("fps") or 0.0) if meta else 0.0
        if error:
            return ActionInferrer._pack(False, error, [], str(match_path), source, fps)
        if abs(fps - ActionInferrer.REQUIRED_FPS) > 1e-3:
            return ActionInferrer._pack(False, "bad_fps", [], str(match_path), source, fps)
        schema = ActionInferrer.load_schema(schema_path or ActionInferrer.default_schema())
        hud_error = ActionInferrer.hud_gate(frames)
        if hud_error:
            return ActionInferrer._pack(False, hud_error, [], str(match_path), source, fps)
        clock_error = ActionInferrer.clock_gate(frames, fps)
        if clock_error:
            return ActionInferrer._pack(False, clock_error, [], str(match_path), source, fps)

        cards = schema["cards"]
        cap = schema["cap"]
        rows = schema["rows"]
        cols = schema["cols"]
        elixir = [ActionInferrer.read_elixir(frame, cap) for frame in frames]
        hands = []
        next_ids = []
        for frame in frames:
            hand, next_id = ActionInferrer.read_hand(frame, cards)
            hands.append(hand)
            next_ids.append(next_id)
        events = ActionInferrer.find_events(elixir, hands, next_ids, cards)
        kept = []
        for event in events:
            tap = ActionInferrer.locate_tap(
                frames, event["t0"], bool(event["is_spell"]), fps, rows, cols
            )
            if tap is None:
                continue
            tap_x, tap_y, grid_row, grid_col, evidence = tap
            kept.append(
                {
                    "frame_index": event["t0"],
                    "evidence_frame": evidence,
                    "card_id": event["card_id"],
                    "slot": event["slot"],
                    "tap_x": tap_x,
                    "tap_y": tap_y,
                    "grid_row": grid_row,
                    "grid_col": grid_col,
                    "is_spell": event["is_spell"],
                }
            )
        return ActionInferrer._pack(True, "", kept, str(match_path), source, fps)

    @staticmethod
    def save_npz(result: dict, out_path) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **result)

    @staticmethod
    def main(argv=None) -> int:
        parser = argparse.ArgumentParser(description="Infer taps from a 2 FPS match folder.")
        parser.add_argument("--input", required=True)
        parser.add_argument("--out", required=True)
        parser.add_argument("--schema", default=None)
        args = parser.parse_args(argv)
        match = Path(args.input)
        if not match.is_dir():
            print(f"missing match folder {match}", file=sys.stderr)
            return 2
        schema = Path(args.schema) if args.schema else ActionInferrer.default_schema()
        if not schema.is_file():
            print(f"missing schema {schema}", file=sys.stderr)
            return 2
        try:
            result = ActionInferrer.infer_match(match, schema)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        out_path = Path(args.out)
        ActionInferrer.save_npz(result, out_path)
        reason = result["reject_reason"].item()
        print(
            f"accepted={int(result['accepted'])} taps={len(result['card_id'])} "
            f"reject={reason} out={out_path}"
        )
        return 0

    @staticmethod
    def _pack(accepted, reason, events, match_dir, source_url, fps) -> dict:
        int_keys = (
            "frame_index",
            "evidence_frame",
            "card_id",
            "slot",
            "grid_row",
            "grid_col",
            "is_spell",
        )
        float_keys = ("tap_x", "tap_y")
        packed = {
            "accepted": np.int32(1 if accepted else 0),
            "reject_reason": np.asarray(reason),
            "source_url": np.asarray(source_url),
            "fps": np.float32(fps),
            "match_dir": np.asarray(match_dir),
        }
        count = len(events)
        for key in int_keys:
            if count == 0:
                packed[key] = np.zeros((0,), dtype=np.int32)
            else:
                packed[key] = np.asarray([event[key] for event in events], dtype=np.int32)
        for key in float_keys:
            if count == 0:
                packed[key] = np.zeros((0,), dtype=np.float32)
            else:
                packed[key] = np.asarray([event[key] for event in events], dtype=np.float32)
        return packed

    @staticmethod
    def hud_gate(frames) -> str | None:
        if not frames:
            return "hud_missing"
        height, width = frames[0].shape[:2]
        rects = ActionInferrer._anchor_rects(width, height)
        tolerance = ActionInferrer.anchor_tolerance(width)
        reference = ActionInferrer._measure_anchors(frames[0], rects)
        for name, sig in reference.items():
            if sig[0] < ActionInferrer._min_anchor_count(name):
                return "hud_missing"
        for frame in frames[1:]:
            current = ActionInferrer._measure_anchors(frame, rects)
            for name, sig in current.items():
                base = reference[name]
                minimum = ActionInferrer._min_anchor_count(name)
                if sig[0] < minimum or sig[0] < ActionInferrer._anchor_ratio(name) * base[0]:
                    return "hud_missing"
                if ActionInferrer._anchor_moved(sig, base, tolerance):
                    return "hud_shift"
        return None

    @staticmethod
    def _min_anchor_count(name: str) -> int:
        if name == "icon":
            return 12
        if name == "timer":
            return 25
        return 8

    @staticmethod
    def _anchor_ratio(name: str) -> float:
        if name == "timer":
            return 0.35
        return 0.55

    @staticmethod
    def _anchor_moved(sig, base, tolerance: float) -> bool:
        return any(abs(sig[index] - base[index]) > tolerance for index in range(1, 5))

    @staticmethod
    def _anchor_rects(width: int, height: int) -> dict:
        pad = ActionInferrer.anchor_pad(width)
        rects = {
            "icon": ActionInferrer._expand(
                ActionInferrer.roi_px(ActionInferrer.ELIXIR_ICON, width, height), pad, pad, width, height
            ),
            "timer": ActionInferrer._expand(
                ActionInferrer.roi_px(ActionInferrer.TIMER, width, height), pad, pad, width, height
            ),
        }
        for index, rect in enumerate(ActionInferrer.hand_rects(width, height)):
            rects[f"card{index}"] = ActionInferrer._expand(rect, 0, pad, width, height)
        rects["next"] = ActionInferrer._expand(
            ActionInferrer.roi_px(ActionInferrer.NEXT, width, height), 0, pad, width, height
        )
        return rects

    @staticmethod
    def _expand(rect, pad_x, pad_y, width, height):
        left, top, right, bottom = rect
        return (
            max(0, left - pad_x),
            max(0, top - pad_y),
            min(width, right + pad_x),
            min(height, bottom + pad_y),
        )

    @staticmethod
    def _measure_anchors(frame, rects) -> dict:
        red = frame[:, :, 0].astype(np.int16)
        green = frame[:, :, 1].astype(np.int16)
        blue = frame[:, :, 2].astype(np.int16)
        purple = (blue > 180) & (red > 120) & (green < 90) & (blue > red)
        dark = frame.max(axis=2) <= 14
        gold = (red > 180) & (green > 140) & (green < 210) & (blue < 90)
        measured = {}
        for name, rect in rects.items():
            if name == "icon":
                mask = purple
            elif name == "timer":
                mask = dark
            else:
                mask = gold
            measured[name] = ActionInferrer._blob_box(mask, rect)
        return measured

    @staticmethod
    def _blob_box(mask, rect):
        left, top, right, bottom = rect
        sub = mask[top:bottom, left:right]
        ys, xs = np.where(sub)
        count = int(xs.size)
        if count == 0:
            return (0, 0.0, 0.0, 0.0, 0.0)
        cx = (float(xs.min()) + float(xs.max())) / 2.0 + left
        cy = (float(ys.min()) + float(ys.max())) / 2.0 + top
        bw = float(xs.max() - xs.min())
        bh = float(ys.max() - ys.min())
        return (count, cx, cy, bw, bh)

    @staticmethod
    def clock_gate(frames, fps: float) -> str | None:
        step = max(1, int(round(fps * ActionInferrer.CLOCK_STEP_SEC)))
        indices = list(range(0, len(frames), step))
        times = []
        for index in indices:
            reading = ActionInferrer.read_timer(frames[index])
            if reading is None:
                return "clock_unreadable"
            times.append(reading)
        if len(times) < 2:
            return "clock_short"
        rates = [abs(times[index + 1] - times[index]) for index in range(len(times) - 1)]
        median = float(np.median(np.asarray(rates, dtype=np.float64)))
        if median >= 1.5:
            return "2x_replay"
        if median < 0.5:
            return "clock_not_realtime"
        return None

    @staticmethod
    def read_timer(frame) -> int | None:
        height, width = frame.shape[:2]
        chars = []
        for rect in ActionInferrer.timer_glyph_rects(width, height):
            char = ActionInferrer._read_glyph(frame, rect)
            if char is None:
                return None
            chars.append(char)
        text = "".join(chars)
        if len(text) != 4 or text[1] != ":" or not text[0].isdigit() or not text[2:].isdigit():
            return None
        seconds = int(text[2:])
        if seconds > 59:
            return None
        return int(text[0]) * 60 + seconds

    @staticmethod
    def _read_glyph(frame, rect):
        left, top, right, bottom, scale = rect
        patch = frame[top:bottom, left:right]
        if patch.shape[0] != 7 * scale or patch.shape[1] != 5 * scale:
            return None
        white = patch[:, :, 0] >= 200
        bits = np.zeros((7, 5), dtype=np.uint8)
        for y in range(7):
            for x in range(5):
                block = white[y * scale : (y + 1) * scale, x * scale : (x + 1) * scale]
                if block.size and float(block.mean()) >= 0.5:
                    bits[y, x] = 1
        best_char = None
        best_distance = 99
        for char, template in ActionInferrer.glyphs().items():
            distance = int(np.sum(bits != template))
            if distance < best_distance:
                best_char = char
                best_distance = distance
        if best_distance == 0:
            return best_char
        return None

    @staticmethod
    def read_elixir(frame, cap: float) -> float:
        height, width = frame.shape[:2]
        left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.ELIXIR_BAR, width, height)
        sub = frame[top:bottom, left:right]
        if sub.size == 0:
            return 0.0
        red = sub[:, :, 0].astype(np.int16)
        green = sub[:, :, 1].astype(np.int16)
        blue = sub[:, :, 2].astype(np.int16)
        fill = (red >= 230) & (blue >= 210) & (green < 160)
        return float(fill.mean() * cap)

    @staticmethod
    def read_hand(frame, cards) -> tuple:
        height, width = frame.shape[:2]
        hand = [
            ActionInferrer._nearest_card(ActionInferrer._inner_color(frame, rect), cards)
            for rect in ActionInferrer.hand_rects(width, height)
        ]
        next_rect = ActionInferrer.roi_px(ActionInferrer.NEXT, width, height)
        next_id = ActionInferrer._nearest_card(ActionInferrer._inner_color(frame, next_rect), cards)
        return hand, next_id

    @staticmethod
    def _inner_color(frame, rect):
        left, top, right, bottom = rect
        inner_left = left + (right - left) // 3
        inner_right = right - (right - left) // 3
        inner_top = top + (bottom - top) // 3
        inner_bottom = bottom - (bottom - top) // 3
        if inner_right <= inner_left or inner_bottom <= inner_top:
            cx = min(frame.shape[1] - 1, max(0, (left + right) // 2))
            cy = min(frame.shape[0] - 1, max(0, (top + bottom) // 2))
            patch = frame[cy : cy + 1, cx : cx + 1]
        else:
            patch = frame[inner_top:inner_bottom, inner_left:inner_right]
        return np.median(patch.reshape(-1, 3), axis=0)

    @staticmethod
    def _nearest_card(rgb, cards) -> int:
        best_id = -1
        best_distance = 1e18
        for card in cards:
            color = np.asarray(ActionInferrer.card_color(card["id"]), dtype=np.float64)
            distance = float(np.sum((rgb - color) ** 2))
            if distance < best_distance:
                best_id = card["id"]
                best_distance = distance
        if best_distance > 45.0 * 45.0:
            return -1
        return int(best_id)

    @staticmethod
    def find_events(elixir, hands, next_ids, cards) -> list:
        costs = {card["id"]: card["cost"] for card in cards}
        spells = {card["id"]: 1 if card["is_spell"] else 0 for card in cards}
        tolerance = ActionInferrer.ELIXIR_TOLERANCE
        events = []
        count = len(elixir)
        for t0 in range(1, count):
            drop = float(elixir[t0 - 1] - elixir[t0])
            swaps = {}
            previous_next = next_ids[t0 - 1]
            for slot_frame in (t0, t0 + 1):
                if slot_frame >= count:
                    continue
                for slot in range(4):
                    old = hands[t0 - 1][slot]
                    new = hands[slot_frame][slot]
                    if old < 0 or new < 0 or previous_next < 0:
                        continue
                    if new == old or new != previous_next:
                        continue
                    if abs(costs[old] - drop) > tolerance:
                        continue
                    if slot not in swaps:
                        swaps[slot] = old
            if len(swaps) != 1:
                continue
            slot, card_id = next(iter(swaps.items()))
            events.append(
                {
                    "t0": t0,
                    "slot": slot,
                    "card_id": card_id,
                    "is_spell": spells[card_id],
                }
            )
        return events

    @staticmethod
    def locate_tap(frames, t0: int, is_spell: bool, fps: float, rows: int, cols: int):
        if t0 <= 0 or t0 >= len(frames):
            return None
        height, width = frames[0].shape[:2]
        arena, ally = ActionInferrer._arena_masks(height, width)
        if is_spell:
            found = ActionInferrer._spell_blob(frames, t0, fps, arena)
            ally_only = False
        else:
            found = ActionInferrer._troop_blob(frames, t0, fps, ally)
            ally_only = True
        if found is None:
            return None
        comps, evidence = found
        tap = ActionInferrer._one_tap(comps, width, height, rows, cols, ally_only)
        if tap is None:
            return None
        tap_x, tap_y, row, col = tap
        return tap_x, tap_y, row, col, evidence

    @staticmethod
    def _arena_masks(height: int, width: int):
        left, top, right, bottom = ActionInferrer.roi_px(ActionInferrer.ARENA, width, height)
        yy = np.arange(height)[:, None]
        xx = np.arange(width)[None, :]
        arena = (yy >= top) & (yy < bottom) & (xx >= left) & (xx < right)
        mid = top + (bottom - top) / 2.0
        # Lower half of the arena. On an even tactical grid that is rows >= rows/2.
        ally = arena & (yy >= mid)
        return arena, ally

    @staticmethod
    def _frames_in_window(t0: int, count: int, fps: float, start: float, end: float) -> list:
        found = []
        for index in range(count):
            dt = (index - t0) / fps
            if start - 1e-6 <= dt <= end + 1e-6:
                found.append(index)
        return found

    @staticmethod
    def _troop_blob(frames, t0: int, fps: float, ally):
        window = ActionInferrer._frames_in_window(
            t0, len(frames), fps, ActionInferrer.TROOP_WINDOW_SEC[0], ActionInferrer.TROOP_WINDOW_SEC[1]
        )
        if not window:
            return None
        # Background is the frame before the drop.
        background = frames[t0 - 1]
        combined = np.zeros(frames[0].shape[:2], dtype=bool)
        best_index = window[0]
        best_count = -1
        for index in window:
            mask = ActionInferrer._clock_pixels(frames[index], background) & ally
            combined |= mask
            pixels = int(mask.sum())
            if pixels > best_count:
                best_count = pixels
                best_index = index
        return ActionInferrer._qualify(combined), best_index

    @staticmethod
    def _spell_blob(frames, t0: int, fps: float, arena):
        window = ActionInferrer._frames_in_window(
            t0, len(frames), fps, ActionInferrer.SPELL_WINDOW_SEC[0], ActionInferrer.SPELL_WINDOW_SEC[1]
        )
        peak = None
        for index in window:
            comps = ActionInferrer._qualify(ActionInferrer._flash_pixels(frames[index]) & arena)
            if not comps:
                continue
            top = max(comp[0] for comp in comps)
            if peak is None or top > peak[0]:
                peak = (top, comps, index)
        if peak is None:
            return None
        return peak[1], peak[2]

    @staticmethod
    def _clock_pixels(frame, background):
        red = frame[:, :, 0]
        green = frame[:, :, 1]
        blue = frame[:, :, 2]
        appeared = blue.astype(np.int16) - background[:, :, 2].astype(np.int16)
        return (blue >= 190) & (red >= 160) & (green >= 180) & (appeared >= 60)

    @staticmethod
    def _flash_pixels(frame):
        red = frame[:, :, 0].astype(np.int16)
        green = frame[:, :, 1].astype(np.int16)
        blue = frame[:, :, 2].astype(np.int16)
        return (red >= 240) & (green >= 210) & ((red + green + blue) >= 560)

    @staticmethod
    def _one_tap(comps, width, height, rows, cols, ally_only):
        if len(comps) != 1:
            return None
        _count, cx, cy, _aspect = comps[0]
        cell = ActionInferrer.snap(cx, cy, width, height, rows, cols)
        if cell is None:
            return None
        row, col = cell
        if ally_only and row < rows // 2:
            return None
        return cx, cy, row, col

    @staticmethod
    def _qualify(mask) -> list:
        good = []
        for comp in ActionInferrer._components(mask):
            count, _cx, _cy, aspect = comp
            if count >= ActionInferrer.MIN_BLOB and aspect <= ActionInferrer.MAX_ASPECT:
                good.append(comp)
        return good

    @staticmethod
    def _components(mask) -> list:
        if mask is None or not np.any(mask):
            return []
        height, width = mask.shape
        seen = np.zeros((height, width), dtype=bool)
        ys, xs = np.where(mask)
        found = []
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            if seen[y0, x0]:
                continue
            seen[y0, x0] = True
            stack = [(y0, x0)]
            count = 0
            sum_x = 0.0
            sum_y = 0.0
            min_x = max_x = x0
            min_y = max_y = y0
            while stack:
                y, x = stack.pop()
                count += 1
                sum_x += x
                sum_y += y
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if ny < 0 or nx < 0 or ny >= height or nx >= width:
                        continue
                    if not mask[ny, nx] or seen[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    stack.append((ny, nx))
            box_w = max_x - min_x + 1
            box_h = max_y - min_y + 1
            aspect = max(box_w, box_h) / min(box_w, box_h)
            found.append((count, sum_x / count, sum_y / count, aspect))
        return found


if __name__ == "__main__":
    raise SystemExit(ActionInferrer.main())
