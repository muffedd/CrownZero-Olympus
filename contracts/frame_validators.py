"""Checks for the state and action messages in state_schema.json.

Bad input raises ContractError. Values are not rewritten to fit.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_SCHEMA_PATH = Path(__file__).with_name("state_schema.json")
_SCHEMA: dict = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


class ContractError(ValueError):
    """Raised when a value breaks state_schema.json."""


@dataclass(frozen=True)
class StateFrame:
    timestamp_ms: int
    source: str
    spatial_grid: np.ndarray
    global_vector: np.ndarray
    legal_card_mask: np.ndarray
    legal_tile_mask: np.ndarray


class Validators:
    """Shape, range, and elixir-legality checks from the schema."""

    SCHEMA = _SCHEMA
    SCHEMA_VERSION = _SCHEMA["version"]
    DECISION_HZ = int(_SCHEMA["decision_hz"])
    SPATIAL_SHAPE = tuple(_SCHEMA["observation_spec"]["spatial_grid"]["shape"])
    GLOBAL_SHAPE = tuple(_SCHEMA["observation_spec"]["global_vector"]["shape"])
    CARD_MASK_SHAPE = (_SCHEMA["action_spec"]["head_1_card_choice"]["choices"],)
    TILE_MASK_SHAPE = tuple(_SCHEMA["action_spec"]["tactical_grid_shape"])
    DECK = _SCHEMA["deck_config"]["cards"]
    NUM_CARDS = len(DECK)
    CARD_COSTS = {c["id"]: c["cost"] for c in DECK}
    CARD_NAMES = {c["name"] for c in DECK}
    CARD_NAME_BY_ID = {c["id"]: c["name"] for c in DECK}
    VALID_SOURCES = frozenset({"usb_phone", "local_sim"})
    STATE_MESSAGE_KEYS = frozenset(k for k in _SCHEMA["runtime_message_contract"]["vision_to_policy"] if not k.startswith("_"))  # "_x" keys are notes, not fields
    ACTION_MESSAGE_KEYS = frozenset(k for k in _SCHEMA["runtime_message_contract"]["policy_to_executor_and_ui"] if not k.startswith("_"))  # "_x" keys are notes, not fields

    # global_vector field layout from observation_spec.global_vector.fields.
    G_ELIXIR, G_TIME, G_DOUBLE, G_OVERTIME = 0, 1, 2, 3
    G_HAND_IDS = slice(4, 8)
    G_HAND_COSTS = slice(8, 12)
    G_NEXT_CARD = 12
    G_KING_HP = slice(13, 19)
    G_ELAPSED = 19
    PLACEMENT_CHANNEL = 13
    _ATOL = 1e-4

    @staticmethod
    def validate_spatial_grid(x: Any) -> np.ndarray:
        """float32 [14, 16, 12]. Axis 0 is the 14 schema channels."""
        arr = Validators._as_array(x, "spatial_grid")
        Validators._check_shape(arr, Validators.SPATIAL_SHAPE, "spatial_grid")
        Validators._check_numeric(arr, "spatial_grid")
        Validators._check_finite(arr, "spatial_grid")
        Validators._check_range(arr, 0.0, 1.0, "spatial_grid")
        Validators._check_binary(arr[Validators.PLACEMENT_CHANNEL], "spatial_grid[valid_troop_placement_mask]")
        return arr.astype(np.float32, copy=False)

    @staticmethod
    def validate_global_vector(x: Any) -> np.ndarray:
        """float32 [20], checked field by field."""
        arr = Validators._as_array(x, "global_vector")
        Validators._check_shape(arr, Validators.GLOBAL_SHAPE, "global_vector")
        Validators._check_numeric(arr, "global_vector")
        Validators._check_finite(arr, "global_vector")
        arr = arr.astype(np.float32, copy=False)

        Validators._check_range(
            arr[[Validators.G_ELIXIR, Validators.G_TIME, Validators.G_ELAPSED]],
            0.0,
            1.0,
            "global_vector[elixir/time/elapsed]",
        )
        Validators._check_binary(
            arr[[Validators.G_DOUBLE, Validators.G_OVERTIME]],
            "global_vector[double_elixir/overtime flags]",
        )

        hand_ids = arr[Validators.G_HAND_IDS]
        Validators._check_integral(hand_ids, "global_vector[hand_card_ids]")
        Validators._check_range(hand_ids, -1, Validators.NUM_CARDS - 1, "global_vector[hand_card_ids]")

        hand_costs = arr[Validators.G_HAND_COSTS]
        Validators._check_range(hand_costs, 0.0, 1.0, "global_vector[hand_card_costs_norm]")
        for slot, (cid, cost) in enumerate(zip(hand_ids, hand_costs)):
            expected = 0.0 if cid < 0 else Validators.CARD_COSTS[int(cid)] / 10.0
            if abs(float(cost) - expected) > Validators._ATOL:
                raise ContractError(
                    f"global_vector: slot {slot} cost_norm {float(cost):.4g} != {expected:.4g} "
                    f"for card id {int(cid)}"
                )
        present = hand_ids[hand_ids >= 0]
        if len(set(present.tolist())) != len(present):
            raise ContractError("global_vector[hand_card_ids]: duplicate card in hand")

        nxt = arr[Validators.G_NEXT_CARD : Validators.G_NEXT_CARD + 1]
        Validators._check_integral(nxt, "global_vector[next_card_id]")
        # Allow -1 when live vision sees an unknown/occluded next-card slot (matches vision/state_extractor.py).
        Validators._check_range(nxt, -1, Validators.NUM_CARDS - 1, "global_vector[next_card_id]")
        Validators._check_range(arr[Validators.G_KING_HP], 0.0, 1.0, "global_vector[tower_hp]")
        return arr

    @staticmethod
    def validate_legal_card_mask(x: Any) -> np.ndarray:
        """[5] mask. Each value is 0 or 1. Slot 0 is wait and stays legal."""
        arr = Validators._as_array(x, "legal_card_mask")
        Validators._check_shape(arr, Validators.CARD_MASK_SHAPE, "legal_card_mask")
        Validators._check_numeric(arr, "legal_card_mask")
        Validators._check_finite(arr, "legal_card_mask")
        Validators._check_binary(arr, "legal_card_mask")
        if arr[0] != 1:
            raise ContractError("legal_card_mask: slot 0 (wait_noop) must always be legal")
        return arr.astype(np.uint8)

    @staticmethod
    def validate_legal_tile_mask(x: Any) -> np.ndarray:
        """[8, 12] mask. Each value is 0 or 1."""
        arr = Validators._as_array(x, "legal_tile_mask")
        Validators._check_shape(arr, Validators.TILE_MASK_SHAPE, "legal_tile_mask")
        Validators._check_numeric(arr, "legal_tile_mask")
        Validators._check_finite(arr, "legal_tile_mask")
        Validators._check_binary(arr, "legal_tile_mask")
        return arr.astype(np.uint8)

    @staticmethod
    def expected_card_mask(global_vector: np.ndarray) -> np.ndarray:
        """Slot i+1 is illegal when that hand card costs more than current elixir, or the slot is empty.

        Elixir and costs are both stored divided by 10, so the schema comparison
        is the comparison of those two fields.
        """
        elixir = float(global_vector[Validators.G_ELIXIR])
        ids = global_vector[Validators.G_HAND_IDS]
        costs = global_vector[Validators.G_HAND_COSTS]
        playable = (ids >= 0) & (costs <= elixir + Validators._ATOL)
        mask = np.empty(Validators.CARD_MASK_SHAPE, dtype=np.uint8)
        mask[0] = 1
        mask[1:] = playable.astype(np.uint8)
        return mask

    @staticmethod
    def check_card_mask_consistency(card_mask: np.ndarray, global_vector: np.ndarray) -> None:
        expected = Validators.expected_card_mask(global_vector)
        if not np.array_equal(card_mask, expected):
            raise ContractError(
                f"legal_card_mask {card_mask.tolist()} inconsistent with elixir/hand "
                f"(expected {expected.tolist()})"
            )

    @staticmethod
    def encode_array_b64(arr: np.ndarray, dtype: str) -> str:
        raw = np.ascontiguousarray(arr, dtype=np.dtype(dtype).newbyteorder("<")).tobytes()
        return base64.b64encode(raw).decode("ascii")

    @staticmethod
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

    @staticmethod
    def validate_state_message(msg: Any) -> StateFrame:
        """Validate a vision_to_policy message and decode its tensors."""
        msg = Validators._load_json(msg, "vision_to_policy")
        Validators._check_keys(msg, Validators.STATE_MESSAGE_KEYS, "vision_to_policy")
        ts = Validators._check_timestamp(msg["timestamp_ms"], "vision_to_policy")
        if msg["source"] not in Validators.VALID_SOURCES:
            raise ContractError(
                f"vision_to_policy.source: {msg['source']!r} not in {sorted(Validators.VALID_SOURCES)}"
            )
        grid = Validators.validate_spatial_grid(
            Validators.decode_array_b64(msg["spatial_grid_b64"], Validators.SPATIAL_SHAPE, "float32", "spatial_grid_b64")
        )
        gvec = Validators.validate_global_vector(msg["global_vector"])
        card_mask = Validators.validate_legal_card_mask(msg["legal_card_mask"])
        tile_mask = Validators.validate_legal_tile_mask(
            Validators.decode_array_b64(msg["legal_tile_mask_b64"], Validators.TILE_MASK_SHAPE, "uint8", "legal_tile_mask_b64")
        )
        Validators.check_card_mask_consistency(card_mask, gvec)
        return StateFrame(ts, msg["source"], grid, gvec, card_mask, tile_mask)

    @staticmethod
    def encode_state_message(frame: StateFrame) -> dict:
        msg = {
            "schema_version": Validators.SCHEMA_VERSION,
            "timestamp_ms": int(frame.timestamp_ms),
            "source": frame.source,
            "spatial_grid_b64": Validators.encode_array_b64(frame.spatial_grid, "float32"),
            "global_vector": [float(v) for v in frame.global_vector],
            "legal_card_mask": [int(v) for v in frame.legal_card_mask],
            "legal_tile_mask_b64": Validators.encode_array_b64(frame.legal_tile_mask, "uint8"),
        }
        Validators.validate_state_message(msg)
        return msg

    @staticmethod
    def validate_action_message(msg: Any) -> dict:
        """Validate a policy_to_executor_and_ui message."""
        msg = Validators._load_json(msg, "policy_to_executor_and_ui")
        name = "policy_to_executor_and_ui"
        Validators._check_keys(msg, Validators.ACTION_MESSAGE_KEYS, name)
        Validators._check_timestamp(msg["timestamp_ms"], name)

        slot = msg["action_card_slot"]
        if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < Validators.CARD_MASK_SHAPE[0]:
            raise ContractError(
                f"{name}.action_card_slot: expected int in [0, {Validators.CARD_MASK_SHAPE[0] - 1}], got {slot!r}"
            )

        zone = Validators._as_array(msg["action_zone_xy"], "action_zone_xy")
        Validators._check_shape(zone, (2,), "action_zone_xy")
        Validators._check_numeric(zone, "action_zone_xy")
        Validators._check_finite(zone, "action_zone_xy")
        Validators._check_integral(zone, "action_zone_xy")
        Validators._check_range(zone[:1], 0, Validators.TILE_MASK_SHAPE[0] - 1, "action_zone_xy[x]")
        Validators._check_range(zone[1:], 0, Validators.TILE_MASK_SHAPE[1] - 1, "action_zone_xy[y]")

        heat = Validators._as_array(msg["heatmap_8x12"], "heatmap_8x12")
        Validators._check_shape(heat, Validators.TILE_MASK_SHAPE, "heatmap_8x12")
        Validators._check_numeric(heat, "heatmap_8x12")
        Validators._check_finite(heat, "heatmap_8x12")
        Validators._check_range(heat, 0.0, 1.0, "heatmap_8x12")

        plays = msg["top3_plays"]
        if not isinstance(plays, list) or len(plays) > 3:
            raise ContractError(f"{name}.top3_plays: expected list of at most 3 entries")
        for i, play in enumerate(plays):
            if not isinstance(play, Mapping) or set(play) != {"card", "zone", "prob"}:
                raise ContractError(f"{name}.top3_plays[{i}]: expected keys card/zone/prob")
            if play["card"] not in Validators.CARD_NAMES:
                raise ContractError(f"{name}.top3_plays[{i}].card: unknown card {play['card']!r}")
            pz = Validators._as_array(play["zone"], f"top3_plays[{i}].zone")
            Validators._check_shape(pz, (2,), f"top3_plays[{i}].zone")
            Validators._check_numeric(pz, f"top3_plays[{i}].zone")
            Validators._check_finite(pz, f"top3_plays[{i}].zone")
            Validators._check_integral(pz, f"top3_plays[{i}].zone")
            Validators._check_range(pz[:1], 0, Validators.TILE_MASK_SHAPE[0] - 1, f"top3_plays[{i}].zone[x]")
            Validators._check_range(pz[1:], 0, Validators.TILE_MASK_SHAPE[1] - 1, f"top3_plays[{i}].zone[y]")
            Validators._check_scalar(play["prob"], 0.0, 1.0, f"top3_plays[{i}].prob")

        Validators._check_scalar(msg["win_prob"], 0.0, 1.0, "win_prob")
        Validators._check_scalar(msg["est_enemy_elixir"], 0.0, 10.0, "est_enemy_elixir")
        Validators._check_scalar(msg["inference_ms"], 0.0, math.inf, "inference_ms")
        return dict(msg)

    @staticmethod
    def _load_json(msg: Any, name: str) -> Any:
        if isinstance(msg, (str, bytes)):
            try:
                return json.loads(msg)
            except json.JSONDecodeError as e:
                raise ContractError(f"{name}: invalid JSON ({e})") from e
        return msg

    @staticmethod
    def _as_array(x: Any, name: str) -> np.ndarray:
        if isinstance(x, np.ndarray):
            return x
        try:
            return np.asarray(x)
        except Exception as e:
            raise ContractError(f"{name}: cannot convert to array ({e})") from e

    @staticmethod
    def _check_shape(arr: np.ndarray, shape: tuple, name: str) -> None:
        if arr.shape != tuple(shape):
            raise ContractError(f"{name}: expected shape {list(shape)}, got {list(arr.shape)}")

    @staticmethod
    def _check_numeric(arr: np.ndarray, name: str) -> None:
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise ContractError(f"{name}: expected numeric dtype, got {arr.dtype}")
        if np.issubdtype(arr.dtype, np.complexfloating):
            raise ContractError(f"{name}: complex dtype not allowed")

    @staticmethod
    def _check_finite(arr: np.ndarray, name: str) -> None:
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            raise ContractError(f"{name}: contains non-finite values (NaN={n_nan}, Inf={n_inf})")

    @staticmethod
    def _check_range(arr: np.ndarray, lo: float, hi: float, name: str) -> None:
        if arr.size and (float(arr.min()) < lo - Validators._ATOL or float(arr.max()) > hi + Validators._ATOL):
            raise ContractError(
                f"{name}: values must be in [{lo}, {hi}], "
                f"got min={float(arr.min()):.4g} max={float(arr.max()):.4g}"
            )

    @staticmethod
    def _check_binary(arr: np.ndarray, name: str) -> None:
        if not np.all((arr == 0) | (arr == 1)):
            raise ContractError(f"{name}: values must be exactly 0 or 1")

    @staticmethod
    def _check_integral(arr: np.ndarray, name: str) -> None:
        if not np.all(arr == np.round(arr)):
            raise ContractError(f"{name}: values must be integers")

    @staticmethod
    def _check_keys(msg: Mapping, expected: frozenset, name: str) -> None:
        if not isinstance(msg, Mapping):
            raise ContractError(f"{name}: expected object, got {type(msg).__name__}")
        keys = set(msg)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ContractError(f"{name}: key mismatch (missing={missing}, extra={extra})")
        if msg["schema_version"] != Validators.SCHEMA_VERSION:
            raise ContractError(f"{name}: schema_version {msg['schema_version']!r} != {Validators.SCHEMA_VERSION!r}")

    @staticmethod
    def _check_timestamp(ts: Any, name: str) -> int:
        if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
            raise ContractError(f"{name}.timestamp_ms: expected non-negative int, got {ts!r}")
        return ts

    @staticmethod
    def _check_scalar(v: Any, lo: float, hi: float, name: str) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ContractError(f"{name}: expected number, got {type(v).__name__}")
        if not math.isfinite(v):
            raise ContractError(f"{name}: non-finite value {v!r}")
        if not lo - Validators._ATOL <= v <= hi + Validators._ATOL:
            raise ContractError(f"{name}: {v} outside [{lo}, {hi}]")
        return float(v)
