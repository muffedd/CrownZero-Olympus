"""Local CPU policy server: 2 Hz states in, policy_to_executor_and_ui messages out.

    python -m serve.policy_server     # model: stable_release/policy.pt (or --model / $POLICY_MODEL); reads ws://127.0.0.1:8765, serves ws://127.0.0.1:8766

Model file: a TorchScript module, forward(spatial[1,56,16,12], global[1,20]) -> dict with
card_logits [1,5], zone_logits [1,96] (or [1,5,96], one row per head-1 choice), win_logit [1], enemy_elixir [1] (0..10).
A tuple in the order (card_logits, zone_logits, win_logit, enemy_elixir) works too.
spatial is 4 frames on the channel axis, oldest first; a new match starts with its first frame repeated 4 times.
Load only model files from our own training: a TorchScript file is a program, and weights_only does not apply to it. PyTorch checkpoints load as plain weights only (weights_only=True). Browsers must come from an allowed dashboard origin (serve/ws_security.py).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from contracts.validators import (
    CARD_MASK_SHAPE, DECK, G_HAND_IDS, G_TIME, SCHEMA, SCHEMA_VERSION, TILE_MASK_SHAPE,
    ContractError, StateFrame, validate_action_message, validate_state_message,
)
from serve.ws_security import WS_MAX_SIZE, allowed_origins

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_URL, HOST, PORT = "ws://127.0.0.1:8765", "127.0.0.1", 8766
ORIGINS = allowed_origins()
CARDS = {c["id"]: c for c in DECK}
OUTPUTS = ("card_logits", "zone_logits", "win_logit", "enemy_elixir")
MASKED = -1e9
NEW_MATCH_GAP_MS = 5000
ZONES = TILE_MASK_SHAPE[0] * TILE_MASK_SHAPE[1]


def legality(frame: StateFrame) -> tuple[np.ndarray, np.ndarray]:
    """-> card mask [5], zone mask [5,96]. Wait is always legal; spells ignore the tile mask."""
    cards = frame.legal_card_mask.astype(bool)
    zones = np.ones((len(cards), ZONES), bool)
    for slot, card_id in enumerate(frame.global_vector[G_HAND_IDS].astype(int), start=1):
        if card_id < 0:
            cards[slot] = False
        elif not CARDS[card_id]["is_spell"]:
            zones[slot] = frame.legal_tile_mask.ravel()
            cards[slot] &= zones[slot].any()
    return cards, zones


class _LeagueCheckpointAdapter(torch.nn.Module):
    """Wraps a ClashRoyaleNet checkpoint to match the 4-output policy_server contract."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, spatial: torch.Tensor, glob: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.net.encode(spatial, glob)
        ctx = encoded["ctx"]
        card_logits = encoded["card_logits"]
        bsz = spatial.shape[0]
        per_slot_zones = torch.stack(
            [
                self.net.decode_zone_logits(
                    encoded,
                    card_choice=torch.full((bsz,), slot, dtype=torch.long, device=spatial.device),
                )
                for slot in range(CARD_MASK_SHAPE[0])
            ],
            dim=1,
        )  # [B, 5, 96]
        win_logit = self.net.win_head(ctx)
        enemy_elixir = 10.0 * torch.sigmoid(self.net.enemy_elixir_head(ctx))
        return {
            "card_logits": card_logits,
            "zone_logits": per_slot_zones,
            "win_logit": win_logit,
            "enemy_elixir": enemy_elixir,
        }


def _load_model(path: Path | str) -> torch.nn.Module:
    """Load a TorchScript policy or a ClashRoyaleNet PyTorch checkpoint."""
    try:
        return torch.jit.load(str(path), map_location="cpu").eval()
    except RuntimeError:
        from ml.league_model import ClashRoyaleNet

        try:
            blob = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError(
                f"{path}: not a TorchScript module and not a plain-weights checkpoint (weights_only=True): {exc}"
            ) from exc
        if not isinstance(blob, dict):
            raise ValueError(f"{path}: unsupported checkpoint format")
        state = None
        for key in ("state_dict", "model_state_dict", "model"):
            inner = blob.get(key)
            if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
                state = inner
                break
        if state is None and blob and all(torch.is_tensor(v) for v in blob.values()):
            state = blob
        if state is None:
            raise ValueError(f"{path}: unsupported checkpoint format")
        variant = str(blob.get("variant", "final"))
        net = ClashRoyaleNet(variant=variant)
        try:
            net.load_state_dict(state, strict=True)
        except RuntimeError:
            stripped = {k.removeprefix("module."): v for k, v in state.items()}
            net.load_state_dict(stripped, strict=True)
        return _LeagueCheckpointAdapter(net).eval()


class Policy:
    def __init__(self, path: Path | str):
        self.model = _load_model(path)
        n = sum(p.numel() for p in self.model.parameters())
        if n >= SCHEMA["model_constraints"]["max_parameters"]:
            raise ValueError(f"{path}: {n} parameters is over the contract's cap")
        self.frames: deque[np.ndarray] = deque(maxlen=SCHEMA["frame_stack"])
        self.last: StateFrame | None = None
        for _ in range(20):  # TorchScript optimises during the first calls
            self._forward(np.zeros(SCHEMA["observation_spec"]["stacked_spatial_input_shape"], np.float32), np.zeros(20, np.float32))

    def _forward(self, spatial: np.ndarray, glob: np.ndarray) -> dict[str, np.ndarray]:
        with torch.inference_mode():
            out = self.model(torch.from_numpy(spatial)[None], torch.from_numpy(glob)[None])
        if isinstance(out, (tuple, list)):
            if len(out) != len(OUTPUTS):
                raise ValueError(f"model returned {len(out)} outputs, expected {len(OUTPUTS)}: {', '.join(OUTPUTS)}")
            out = dict(zip(OUTPUTS, out))
        return {k: v.detach().double().numpy() for k, v in out.items()}

    def _push(self, f: StateFrame) -> None:
        p = self.last
        if p is None or f.source != p.source or f.global_vector[G_TIME] < p.global_vector[G_TIME] - 0.02 \
                or abs(f.timestamp_ms - p.timestamp_ms) > NEW_MATCH_GAP_MS:
            self.frames.clear()
            self.frames.extend([f.spatial_grid] * (self.frames.maxlen - 1))
        elif f.timestamp_ms == p.timestamp_ms:
            # A stale fallback frame re-sent with the same capture timestamp: appending it again would push the
            # real motion history out of the 4-frame stack.
            self.last = f
            return
        self.frames.append(f.spatial_grid)
        self.last = f

    def act(self, frame: StateFrame) -> dict:
        """Action message for one state; its timestamp_ms is the state's, so the two can be matched."""
        t0 = time.perf_counter()
        self._push(frame)
        out = self._forward(np.concatenate(self.frames), frame.global_vector.astype(np.float32))
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ContractError("model output contains NaN or Inf")
        cards, zones = legality(frame)
        card_p = softmax(np.where(cards, out["card_logits"].reshape(CARD_MASK_SHAPE), MASKED))
        zone_p = softmax(np.where(zones, out["zone_logits"].reshape(-1, ZONES), MASKED))  # [5,96]
        slot = int(card_p.argmax())
        joint = np.where(cards[:, None] & zones, card_p[:, None] * zone_p, 0)[1:]  # plays only, wait excluded
        shown = slot or 1 + int(card_p[1:].argmax())  # while waiting, the heatmap shows the likeliest play
        ids = frame.global_vector[G_HAND_IDS].astype(int)
        top = [divmod(int(k), ZONES) for k in joint.ravel().argsort()[::-1][:3] if joint.flat[k] > 0]
        rc = lambda z: [int(v) for v in divmod(int(z), TILE_MASK_SHAPE[1])]
        msg = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_ms": frame.timestamp_ms,
            "action_card_slot": slot,
            "action_zone_xy": rc(zone_p[slot].argmax()) if slot else [0, 0],  # [row, col]
            "heatmap_8x12": (zone_p[shown] * cards[shown]).reshape(TILE_MASK_SHAPE).tolist(),
            "top3_plays": [{"card": CARDS[ids[s]]["name"], "zone": rc(z), "prob": float(joint[s, z])} for s, z in top],
            "win_prob": float(1 / (1 + np.exp(-np.clip(out["win_logit"].item(), -50, 50)))),
            "est_enemy_elixir": float(np.clip(out["enemy_elixir"].item(), 0, 10)),
            "inference_ms": (time.perf_counter() - t0) * 1000,
        }
        return validate_action_message(msg)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


async def run(policy: Policy, state_url: str = STATE_URL, host: str = HOST, port: int = PORT) -> None:
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import broadcast, serve
    from websockets.exceptions import WebSocketException

    clients: set = set()

    async def subscribe(ws):
        clients.add(ws)
        try:
            await ws.wait_closed()
        finally:
            clients.discard(ws)

    async with serve(subscribe, host, port, origins=ORIGINS, max_size=WS_MAX_SIZE):
        print(f"[policy] {state_url} -> ws://{host}:{port}", flush=True)
        while True:
            try:
                async with connect(state_url, max_size=WS_MAX_SIZE) as states:
                    async for raw in states:
                        try:
                            action = policy.act(validate_state_message(raw))
                        except ContractError as e:
                            print(f"[policy] skipped state: {e}", flush=True)
                            continue
                        broadcast(clients, json.dumps(action))  # never waits for a slow or dead UI
            except (OSError, WebSocketException) as exc:
                logger.debug("state publisher connection lost (%s); retrying", exc)
            await asyncio.sleep(0.25)  # publisher is down or restarting


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=os.environ.get("POLICY_MODEL", REPO_ROOT / "stable_release/policy.pt"))
    p.add_argument("--state-url", default=STATE_URL)
    p.add_argument("--port", type=int, default=PORT)
    a = p.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))  # one thread per core took 70 ms instead of 2 when the laptop was busy
    try:
        asyncio.run(run(Policy(a.model), a.state_url, port=a.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
