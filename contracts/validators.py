"""Strict validators for the PS-AI-02 state/action contract.

Every tensor or message that crosses a process boundary (vision -> policy,
policy -> executor/UI) must pass through these checks. Anything malformed
raises ``ContractError``; nothing is silently coerced.

Also provides a deterministic mock state publisher so the UI and policy
server can be exercised before live phone vision exists:

    python -m contracts.validators --mock-publish            # ws://127.0.0.1:8765
    python -m contracts.validators --mock-publish --seed 7 --hz 2
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA_PATH = Path(__file__).with_name("state_schema.json")
SCHEMA: dict = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

SCHEMA_VERSION: str = SCHEMA["version"]
SPATIAL_SHAPE = tuple(SCHEMA["observation_spec"]["spatial_grid"]["shape"])  # (14, 16, 12)
GLOBAL_SHAPE = tuple(SCHEMA["observation_spec"]["global_vector"]["shape"])  # (20,)
CARD_MASK_SHAPE = (SCHEMA["action_spec"]["head_1_card_choice"]["choices"],)  # (5,)
TILE_MASK_SHAPE = tuple(SCHEMA["action_spec"]["tactical_grid_shape"])  # (8, 12)
DECISION_HZ: int = SCHEMA["decision_hz"]

DECK = SCHEMA["deck_config"]["cards"]
NUM_CARDS = len(DECK)
CARD_COSTS = {c["id"]: c["cost"] for c in DECK}
CARD_NAMES = {c["name"] for c in DECK}
SPELL_IDS = frozenset(c["id"] for c in DECK if c["is_spell"])
VALID_SOURCES = frozenset({"usb_phone", "local_sim"})

# Keys starting with "_" in the schema examples are notes, not message fields.
STATE_MESSAGE_KEYS = frozenset(k for k in SCHEMA["runtime_message_contract"]["vision_to_policy"] if not k.startswith("_"))
ACTION_MESSAGE_KEYS = frozenset(k for k in SCHEMA["runtime_message_contract"]["policy_to_executor_and_ui"] if not k.startswith("_"))

# Global vector field layout (see observation_spec.global_vector.fields).
G_ELIXIR, G_TIME, G_DOUBLE, G_OVERTIME = 0, 1, 2, 3
G_HAND_IDS = slice(4, 8)
G_HAND_COSTS = slice(8, 12)
G_NEXT_CARD = 12
G_KING_HP = slice(13, 19)
G_ELAPSED = 19
VALID_PLACEMENT_CHANNEL = 13

# Action zone is [row, col]; troops may only be placed in TROOP_ROWS, spells anywhere.
ZONE_SPEC = SCHEMA["action_spec"]["action_zone"]
TROOP_ROWS = range(ZONE_SPEC["troop_rows"][0], ZONE_SPEC["troop_rows"][1] + 1)  # tactical rows 4..7
_GRID_ROWS_PER_ZONE = SPATIAL_SHAPE[1] // TILE_MASK_SHAPE[0]  # 2 spatial rows per tactical row
FIRST_TROOP_GRID_ROW = TROOP_ROWS.start * _GRID_ROWS_PER_ZONE  # spatial row 8

_ATOL = 1e-4


class ContractError(ValueError):
    """Raised when data violates state_schema.json."""


# ---------------------------------------------------------------------------
# Low-level checks
# ---------------------------------------------------------------------------

def _as_array(x: Any, name: str) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    try:
        return np.asarray(x)
    except Exception as e:  # ragged lists etc.
        raise ContractError(f"{name}: cannot convert to array ({e})") from e


def _check_shape(arr: np.ndarray, shape: tuple, name: str) -> None:
    if arr.shape != tuple(shape):
        raise ContractError(f"{name}: expected shape {list(shape)}, got {list(arr.shape)}")


def _check_numeric(arr: np.ndarray, name: str) -> None:
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ContractError(f"{name}: expected numeric dtype, got {arr.dtype}")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ContractError(f"{name}: complex dtype not allowed")


def _check_finite(arr: np.ndarray, name: str) -> None:
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise ContractError(f"{name}: contains non-finite values (NaN={n_nan}, Inf={n_inf})")


def _check_range(arr: np.ndarray, lo: float, hi: float, name: str) -> None:
    if arr.size and (arr.min() < lo - _ATOL or arr.max() > hi + _ATOL):
        raise ContractError(
            f"{name}: values must be in [{lo}, {hi}], got min={arr.min():.4g} max={arr.max():.4g}"
        )


def _check_binary(arr: np.ndarray, name: str) -> None:
    if not np.all((arr == 0) | (arr == 1)):
        raise ContractError(f"{name}: values must be exactly 0 or 1")


def _check_integral(arr: np.ndarray, name: str) -> None:
    if not np.all(arr == np.round(arr)):
        raise ContractError(f"{name}: values must be integers")


# ---------------------------------------------------------------------------
# Tensor validators
# ---------------------------------------------------------------------------

def validate_spatial_grid(x: Any) -> np.ndarray:
    """Validate a float32 [14,16,12] spatial grid. Returns it as float32."""
    arr = _as_array(x, "spatial_grid")
    _check_shape(arr, SPATIAL_SHAPE, "spatial_grid")
    _check_numeric(arr, "spatial_grid")
    _check_finite(arr, "spatial_grid")
    _check_range(arr, 0.0, 1.0, "spatial_grid")
    placement = arr[VALID_PLACEMENT_CHANNEL]
    _check_binary(placement, "spatial_grid[valid_troop_placement_mask]")
    if placement[:FIRST_TROOP_GRID_ROW].any():
        raise ContractError(
            f"spatial_grid[valid_troop_placement_mask]: rows 0..{FIRST_TROOP_GRID_ROW - 1} must be 0 "
            f"(troops only in tactical rows {TROOP_ROWS.start}..{TROOP_ROWS.stop - 1})"
        )
    return arr.astype(np.float32, copy=False)


def validate_global_vector(x: Any) -> np.ndarray:
    """Validate the float32 [20] global vector field-by-field. Returns float32."""
    arr = _as_array(x, "global_vector")
    _check_shape(arr, GLOBAL_SHAPE, "global_vector")
    _check_numeric(arr, "global_vector")
    _check_finite(arr, "global_vector")
    arr = arr.astype(np.float32, copy=False)

    _check_range(arr[[G_ELIXIR, G_TIME, G_ELAPSED]], 0.0, 1.0, "global_vector[elixir/time/elapsed]")
    _check_binary(arr[[G_DOUBLE, G_OVERTIME]], "global_vector[double_elixir/overtime flags]")

    hand_ids = arr[G_HAND_IDS]
    _check_integral(hand_ids, "global_vector[hand_card_ids]")
    _check_range(hand_ids, -1, NUM_CARDS - 1, "global_vector[hand_card_ids]")

    hand_costs = arr[G_HAND_COSTS]
    _check_range(hand_costs, 0.0, 1.0, "global_vector[hand_card_costs_norm]")
    for slot, (cid, cost) in enumerate(zip(hand_ids, hand_costs)):
        expected = 0.0 if cid < 0 else CARD_COSTS[int(cid)] / 10.0
        if abs(cost - expected) > _ATOL:
            raise ContractError(
                f"global_vector: slot {slot} cost_norm {cost:.4g} != {expected:.4g} for card id {int(cid)}"
            )
    present = hand_ids[hand_ids >= 0]
    if len(set(present.tolist())) != len(present):
        raise ContractError("global_vector[hand_card_ids]: duplicate card in hand")

    nxt = arr[G_NEXT_CARD : G_NEXT_CARD + 1]
    _check_integral(nxt, "global_vector[next_card_id]")
    _check_range(nxt, -1, NUM_CARDS - 1, "global_vector[next_card_id]")  # -1 = unreadable / off-deck

    _check_range(arr[G_KING_HP], 0.0, 1.0, "global_vector[tower_hp]")
    return arr


def validate_legal_card_mask(x: Any) -> np.ndarray:
    """Validate the [5] card-choice mask (slot 0 = wait/no-op, always legal)."""
    arr = _as_array(x, "legal_card_mask")
    _check_shape(arr, CARD_MASK_SHAPE, "legal_card_mask")
    _check_numeric(arr, "legal_card_mask")
    _check_finite(arr, "legal_card_mask")
    _check_binary(arr, "legal_card_mask")
    if arr[0] != 1:
        raise ContractError("legal_card_mask: slot 0 (wait_noop) must always be legal")
    return arr.astype(np.uint8)


def validate_legal_tile_mask(x: Any) -> np.ndarray:
    """Validate the [8,12] tactical-zone placement mask."""
    arr = _as_array(x, "legal_tile_mask")
    _check_shape(arr, TILE_MASK_SHAPE, "legal_tile_mask")
    _check_numeric(arr, "legal_tile_mask")
    _check_finite(arr, "legal_tile_mask")
    _check_binary(arr, "legal_tile_mask")
    if arr[: TROOP_ROWS.start].any():
        raise ContractError(f"legal_tile_mask: rows 0..{TROOP_ROWS.start - 1} must be 0 (troops only in rows {TROOP_ROWS.start}..{TROOP_ROWS.stop - 1})")
    return arr.astype(np.uint8)


def expected_card_mask(global_vector: np.ndarray) -> np.ndarray:
    """Legality rule from the schema: slot i is illegal when cost[i] > elixir (or slot empty)."""
    elixir = global_vector[G_ELIXIR]
    ids = global_vector[G_HAND_IDS]
    costs = global_vector[G_HAND_COSTS]
    playable = (ids >= 0) & (costs <= elixir + _ATOL)
    return np.concatenate([[1], playable.astype(np.uint8)]).astype(np.uint8)


def tile_mask_from_placement(placement: np.ndarray) -> np.ndarray:
    """8x12 legal tiles from the 16x12 placement channel: tactical row r = spatial rows 2r, 2r+1;
    a tile is legal only if both cells are legal."""
    p = np.asarray(placement).reshape(TILE_MASK_SHAPE[0], _GRID_ROWS_PER_ZONE, TILE_MASK_SHAPE[1])
    return p.min(axis=1).astype(np.uint8)


def check_tile_mask_consistency(tile_mask: np.ndarray, spatial_grid: np.ndarray) -> None:
    expected = tile_mask_from_placement(spatial_grid[VALID_PLACEMENT_CHANNEL])
    if not np.array_equal(tile_mask, expected):
        bad = np.argwhere(tile_mask != expected)[:3].tolist()
        raise ContractError(f"legal_tile_mask inconsistent with valid_troop_placement_mask at [row, col] {bad}")


def check_card_mask_consistency(card_mask: np.ndarray, global_vector: np.ndarray) -> None:
    expected = expected_card_mask(global_vector)
    if not np.array_equal(card_mask, expected):
        raise ContractError(
            f"legal_card_mask {card_mask.tolist()} inconsistent with elixir/hand "
            f"(expected {expected.tolist()})"
        )


# ---------------------------------------------------------------------------
# Base64 tensor codecs (little-endian, C order)
# ---------------------------------------------------------------------------

def encode_array_b64(arr: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.dtype(dtype).newbyteorder("<")).tobytes()).decode("ascii")


def decode_array_b64(s: Any, shape: tuple, dtype: str, name: str) -> np.ndarray:
    if not isinstance(s, str):
        raise ContractError(f"{name}: expected base64 string, got {type(s).__name__}")
    try:
        raw = base64.b64decode(s, validate=True)
    except Exception as e:
        raise ContractError(f"{name}: invalid base64 ({e})") from e
    dt = np.dtype(dtype).newbyteorder("<")
    expected_bytes = int(np.prod(shape)) * dt.itemsize
    if len(raw) != expected_bytes:
        raise ContractError(
            f"{name}: expected {expected_bytes} bytes for {dtype}{list(shape)}, got {len(raw)}"
        )
    return np.frombuffer(raw, dtype=dt).reshape(shape).astype(dtype)


# ---------------------------------------------------------------------------
# Message validators
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StateFrame:
    timestamp_ms: int
    source: str
    spatial_grid: np.ndarray  # float32 [14,16,12]
    global_vector: np.ndarray  # float32 [20]
    legal_card_mask: np.ndarray  # uint8 [5]
    legal_tile_mask: np.ndarray  # uint8 [8,12]


def _check_keys(msg: Mapping, expected: frozenset, name: str) -> None:
    if not isinstance(msg, Mapping):
        raise ContractError(f"{name}: expected object, got {type(msg).__name__}")
    keys = set(msg)
    if keys != expected:
        missing, extra = sorted(expected - keys), sorted(keys - expected)
        raise ContractError(f"{name}: key mismatch (missing={missing}, extra={extra})")
    if msg["schema_version"] != SCHEMA_VERSION:
        raise ContractError(f"{name}: schema_version {msg['schema_version']!r} != {SCHEMA_VERSION!r}")


def _check_timestamp(ts: Any, name: str) -> int:
    if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
        raise ContractError(f"{name}.timestamp_ms: expected non-negative int, got {ts!r}")
    return ts


def validate_state_message(msg: Any) -> StateFrame:
    """Validate a vision_to_policy message (dict or JSON string) and decode its tensors."""
    if isinstance(msg, (str, bytes)):
        try:
            msg = json.loads(msg)
        except json.JSONDecodeError as e:
            raise ContractError(f"vision_to_policy: invalid JSON ({e})") from e
    _check_keys(msg, STATE_MESSAGE_KEYS, "vision_to_policy")
    ts = _check_timestamp(msg["timestamp_ms"], "vision_to_policy")
    if msg["source"] not in VALID_SOURCES:
        raise ContractError(f"vision_to_policy.source: {msg['source']!r} not in {sorted(VALID_SOURCES)}")

    grid = validate_spatial_grid(
        decode_array_b64(msg["spatial_grid_b64"], SPATIAL_SHAPE, "float32", "spatial_grid_b64")
    )
    gvec = validate_global_vector(msg["global_vector"])
    card_mask = validate_legal_card_mask(msg["legal_card_mask"])
    tile_mask = validate_legal_tile_mask(
        decode_array_b64(msg["legal_tile_mask_b64"], TILE_MASK_SHAPE, "uint8", "legal_tile_mask_b64")
    )
    check_card_mask_consistency(card_mask, gvec)
    check_tile_mask_consistency(tile_mask, grid)
    return StateFrame(ts, msg["source"], grid, gvec, card_mask, tile_mask)


def encode_state_message(frame: StateFrame) -> dict:
    """Build a vision_to_policy message from tensors (validated before returning)."""
    msg = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_ms": int(frame.timestamp_ms),
        "source": frame.source,
        "spatial_grid_b64": encode_array_b64(frame.spatial_grid, "float32"),
        "global_vector": [float(v) for v in frame.global_vector],
        "legal_card_mask": [int(v) for v in frame.legal_card_mask],
        "legal_tile_mask_b64": encode_array_b64(frame.legal_tile_mask, "uint8"),
    }
    validate_state_message(msg)
    return msg


def validate_action_message(msg: Any) -> dict:
    """Validate a policy_to_executor_and_ui message."""
    if isinstance(msg, (str, bytes)):
        try:
            msg = json.loads(msg)
        except json.JSONDecodeError as e:
            raise ContractError(f"policy_to_executor_and_ui: invalid JSON ({e})") from e
    name = "policy_to_executor_and_ui"
    _check_keys(msg, ACTION_MESSAGE_KEYS, name)
    _check_timestamp(msg["timestamp_ms"], name)

    slot = msg["action_card_slot"]
    if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < CARD_MASK_SHAPE[0]:
        raise ContractError(f"{name}.action_card_slot: expected int in [0, {CARD_MASK_SHAPE[0] - 1}], got {slot!r}")

    zone = _as_array(msg["action_zone_xy"], "action_zone_xy")
    _check_shape(zone, (2,), "action_zone_xy")
    _check_numeric(zone, "action_zone_xy")
    _check_finite(zone, "action_zone_xy")
    _check_integral(zone, "action_zone_xy")
    _check_range(zone[:1], 0, TILE_MASK_SHAPE[0] - 1, "action_zone_xy[row]")
    _check_range(zone[1:], 0, TILE_MASK_SHAPE[1] - 1, "action_zone_xy[col]")

    heat = _as_array(msg["heatmap_8x12"], "heatmap_8x12")
    _check_shape(heat, TILE_MASK_SHAPE, "heatmap_8x12")
    _check_numeric(heat, "heatmap_8x12")
    _check_finite(heat, "heatmap_8x12")
    _check_range(heat, 0.0, 1.0, "heatmap_8x12")

    plays = msg["top3_plays"]
    if not isinstance(plays, list) or len(plays) > 3:
        raise ContractError(f"{name}.top3_plays: expected list of at most 3 entries")
    for i, p in enumerate(plays):
        if not isinstance(p, Mapping) or set(p) != {"card", "zone", "prob"}:
            raise ContractError(f"{name}.top3_plays[{i}]: expected keys card/zone/prob")
        if p["card"] not in CARD_NAMES:
            raise ContractError(f"{name}.top3_plays[{i}].card: unknown card {p['card']!r}")
        pz = _as_array(p["zone"], f"top3_plays[{i}].zone")
        _check_shape(pz, (2,), f"top3_plays[{i}].zone")
        _check_numeric(pz, f"top3_plays[{i}].zone")
        _check_finite(pz, f"top3_plays[{i}].zone")
        _check_scalar(p["prob"], 0.0, 1.0, f"top3_plays[{i}].prob")

    _check_scalar(msg["win_prob"], 0.0, 1.0, "win_prob")
    _check_scalar(msg["est_enemy_elixir"], 0.0, 10.0, "est_enemy_elixir")
    _check_scalar(msg["inference_ms"], 0.0, math.inf, "inference_ms")
    return dict(msg)


def _check_scalar(v: Any, lo: float, hi: float, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ContractError(f"{name}: expected number, got {type(v).__name__}")
    if not math.isfinite(v):
        raise ContractError(f"{name}: non-finite value {v!r}")
    if not lo - _ATOL <= v <= hi + _ATOL:
        raise ContractError(f"{name}: {v} outside [{lo}, {hi}]")
    return float(v)


def validate_action_for_state(action_card_slot: int, action_zone: Any, frame: StateFrame) -> None:
    """Check an action (head-1 index, [row, col]) is legal in the state it was taken from.

    Slot 0 waits and needs no zone check. A troop must target a legal tile in rows 4..7;
    a spell may target any of the 96 zones.
    """
    if isinstance(action_card_slot, bool) or not isinstance(action_card_slot, (int, np.integer))             or not 0 <= action_card_slot < CARD_MASK_SHAPE[0]:
        raise ContractError(f"action_card_slot: expected int in [0, {CARD_MASK_SHAPE[0] - 1}], got {action_card_slot!r}")
    if not frame.legal_card_mask[action_card_slot]:
        raise ContractError(f"action_card_slot {action_card_slot} is masked illegal in this state")
    if action_card_slot == 0:
        return
    zone = _as_array(action_zone, "action_zone")
    _check_shape(zone, (2,), "action_zone")
    _check_numeric(zone, "action_zone")
    _check_finite(zone, "action_zone")
    _check_integral(zone, "action_zone")
    row, col = int(zone[0]), int(zone[1])
    if not (0 <= row < TILE_MASK_SHAPE[0] and 0 <= col < TILE_MASK_SHAPE[1]):
        raise ContractError(f"action_zone [{row}, {col}] outside the 8x12 grid")
    card_id = int(frame.global_vector[G_HAND_IDS][action_card_slot - 1])
    if card_id in SPELL_IDS:
        return
    if row not in TROOP_ROWS:
        raise ContractError(f"action_zone row {row}: troops only in rows {TROOP_ROWS.start}..{TROOP_ROWS.stop - 1}")
    if not frame.legal_tile_mask[row, col]:
        raise ContractError(f"action_zone [{row}, {col}] is not a legal troop tile")


# ---------------------------------------------------------------------------
# Deterministic mock state generator + 2 Hz WebSocket publisher
# ---------------------------------------------------------------------------

def mock_state_frame(index: int, seed: int = 0) -> StateFrame:
    """Return the ``index``-th frame of a reproducible synthetic match.

    Pure function of (index, seed): the same pair always yields identical bytes,
    so downstream tests can assert on exact payloads.
    """
    rng = np.random.default_rng([seed, index])
    period_ms = 1000 // DECISION_HZ
    t_ms = index * period_ms
    match_len_s = 180.0

    grid = np.zeros(SPATIAL_SHAPE, dtype=np.float32)
    # Sparse unit occupancy in the 12 unit channels.
    occupied = rng.random((12,) + SPATIAL_SHAPE[1:]) < 0.04
    grid[:12] = np.where(occupied, rng.uniform(0.1, 1.0, occupied.shape), 0.0)
    # Towers: fixed cells with slowly decaying HP.
    hp = max(0.0, 1.0 - index / 2000.0)
    for r, c in [(1, 2), (1, 9), (0, 5), (14, 2), (14, 9), (15, 5)]:
        grid[12, r, c] = hp
    # Valid placement: own half (bottom 8 rows of 16).
    grid[VALID_PLACEMENT_CHANNEL, SPATIAL_SHAPE[1] // 2 :, :] = 1.0

    # Rotate through the deck: hand = 4 cards starting at index-dependent offset.
    start = (index // 4) % NUM_CARDS
    hand = [(start + k) % NUM_CARDS for k in range(4)]
    elixir = float((index % 21) / 2.0)  # 0 .. 10 in 0.5 steps
    gvec = np.zeros(GLOBAL_SHAPE, dtype=np.float32)
    gvec[G_ELIXIR] = elixir / 10.0
    gvec[G_TIME] = min(1.0, (t_ms / 1000.0) / match_len_s)
    gvec[G_DOUBLE] = 1.0 if t_ms / 1000.0 >= 120.0 else 0.0
    gvec[G_OVERTIME] = 1.0 if t_ms / 1000.0 >= match_len_s else 0.0
    gvec[G_HAND_IDS] = hand
    gvec[G_HAND_COSTS] = [CARD_COSTS[c] / 10.0 for c in hand]
    gvec[G_NEXT_CARD] = (start + 4) % NUM_CARDS
    gvec[G_KING_HP] = hp
    gvec[G_ELAPSED] = min(1.0, (index % 4) * period_ms / 1000.0 / 10.0)  # hand rotates every 4 frames

    tile_mask = np.zeros(TILE_MASK_SHAPE, dtype=np.uint8)
    tile_mask[TILE_MASK_SHAPE[0] // 2 :, :] = 1

    return StateFrame(
        timestamp_ms=t_ms,
        source="local_sim",
        spatial_grid=grid,
        global_vector=gvec,
        legal_card_mask=expected_card_mask(gvec),
        legal_tile_mask=tile_mask,
    )


def mock_state_message(index: int, seed: int = 0) -> dict:
    return encode_state_message(mock_state_frame(index, seed))


async def run_mock_publisher(
    host: str = "127.0.0.1",
    port: int = 8765,
    hz: float = DECISION_HZ,
    seed: int = 0,
    max_frames: int | None = None,
) -> None:
    """Broadcast validated mock vision_to_policy frames to every connected client at ``hz``."""
    from websockets.asyncio.server import broadcast, serve
    from serve.ws_security import WS_MAX_SIZE, allowed_origins

    clients: set = set()

    async def handler(ws):
        clients.add(ws)
        try:
            await ws.wait_closed()
        finally:
            clients.discard(ws)

    period = 1.0 / hz
    async with serve(handler, host, port, origins=allowed_origins(), max_size=WS_MAX_SIZE):
        print(f"[mock] publishing on ws://{host}:{port} at {hz} Hz (seed={seed})", flush=True)
        index = 0
        next_tick = time.monotonic()
        while max_frames is None or index < max_frames:
            broadcast(clients, json.dumps(mock_state_message(index, seed)))
            index += 1
            next_tick += period
            await asyncio.sleep(max(0.0, next_tick - time.monotonic()))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock-publish", action="store_true", help="run the mock WebSocket state publisher")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--hz", type=float, default=DECISION_HZ)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args(argv)
    if not args.mock_publish:
        p.print_help()
        return
    try:
        asyncio.run(run_mock_publisher(args.host, args.port, args.hz, args.seed, args.max_frames))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
