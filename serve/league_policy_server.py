"""Local CPU policy serving engine for PS-AI-02 Clash Royale.

Pure model-serving plumbing:
- Loads ``ml.league_model.build_model()`` and an optional ``--checkpoint <path.pt>`` on CPU.
- Maintains a rolling 4-frame spatial history buffer (``[56, 16, 12]`` or ``[14, 16, 12]``).
- Validates every incoming ``vision_to_policy`` message and outgoing
  ``policy_to_executor_and_ui`` message against ``contracts/frame_validators.py``.
- Applies contract legality masking (``-1e9``) using card metadata loaded
  dynamically from ``contracts/state_schema.json``.

CLI usage:
    python -m serve.league_policy_server --self-test
    python -m serve.league_policy_server --checkpoint path/to/model.pt --self-test
    python -m serve.league_policy_server --host 127.0.0.1 --port 8766
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import ContractError, StateFrame, Validators  # noqa: E402

MASK_NEG_INF = -1e9
TACTICAL_ROWS, TACTICAL_COLS = Validators.TILE_MASK_SHAPE
NUM_ZONES = TACTICAL_ROWS * TACTICAL_COLS
NUM_CARD_CHOICES = Validators.CARD_MASK_SHAPE[0]
DEFAULT_FRAME_STACK = int(Validators.SCHEMA["frame_stack"])


def _load_card_spell_map() -> dict[int, bool]:
    return {int(card["id"]): bool(card["is_spell"]) for card in Validators.DECK}


def _extract_state_dict(blob: Any) -> dict[str, torch.Tensor]:
    if isinstance(blob, nn.Module):
        return blob.state_dict()
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key not in blob:
                continue
            inner = blob[key]
            if isinstance(inner, nn.Module):
                return inner.state_dict()
            if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
                return inner
        if blob and all(torch.is_tensor(v) for v in blob.values()):
            return blob
    raise ValueError("checkpoint does not contain a valid PyTorch state_dict")


def _verify_manifest_hash(checkpoint_path: Path) -> None:
    """If a ``manifest.json`` sits next to ``model.pt``, the file must match its recorded SHA-256."""
    manifest_path = checkpoint_path.parent / "manifest.json"
    if checkpoint_path.name != "model.pt" or not manifest_path.is_file():
        return
    try:
        expected = json.loads(manifest_path.read_text(encoding="utf-8")).get("checkpoint_sha256")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot read manifest {manifest_path}: {exc}") from exc
    if not expected:
        return
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(
            f"checkpoint {checkpoint_path} does not match {manifest_path.name} "
            f"(sha256 {digest[:12]}..., expected {str(expected)[:12]}...). Refusing to load it."
        )


def _load_checkpoint_into_model(model: nn.Module, checkpoint_path: Path) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint_path}. "
            "Try stable_release/v4-frozen/model.pt (untrained frontier-model initial weights (runs/v2_frontier_init.pt), 1,742,593 params, origin not yet confirmed, not a trained policy)."
        )
    _verify_manifest_hash(checkpoint_path)
    # Plain weights only. A pickled checkpoint can run code when loaded, so there is no fallback.
    try:
        blob = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"failed to read checkpoint {checkpoint_path} as plain weights (weights_only=True): {exc}"
        ) from exc

    state = _extract_state_dict(blob)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        stripped = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(stripped, strict=True)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    exp = np.exp(shifted)
    denom = float(np.sum(exp))
    if denom <= 0.0 or not math.isfinite(denom):
        return np.full_like(arr, 1.0 / arr.size, dtype=np.float64)
    return exp / denom


def _sigmoid_scalar(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class RollingFrameStack:
    """Fixed-depth rolling spatial history buffer outputting ``[14*k, 16, 12]``."""

    def __init__(self, frame_stack: int = DEFAULT_FRAME_STACK) -> None:
        if frame_stack < 1:
            raise ValueError(f"frame_stack must be >= 1, got {frame_stack}")
        self.frame_stack = int(frame_stack)
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)

    @property
    def output_shape(self) -> tuple[int, int, int]:
        c, h, w = Validators.SPATIAL_SHAPE
        return (c * self.frame_stack, h, w)

    def __len__(self) -> int:
        return len(self._frames)

    def reset(self) -> None:
        self._frames.clear()

    def push(self, spatial_grid: np.ndarray) -> np.ndarray:
        """Append a single ``[14, 16, 12]`` frame and return the stacked tensor."""
        grid = Validators.validate_spatial_grid(spatial_grid)
        frame_copy = np.array(grid, dtype=np.float32, copy=True)
        if not self._frames:
            for _ in range(self.frame_stack):
                self._frames.append(frame_copy.copy())
        else:
            self._frames.append(frame_copy)
        if self.frame_stack == 1:
            return self._frames[-1].copy()
        return np.concatenate(list(self._frames), axis=0).astype(np.float32, copy=False)


class PolicyEngine:
    """CPU policy inference engine with schema validation and legality masking."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        model: nn.Module | None = None,
        variant: str = "final",
        frame_stack: int = DEFAULT_FRAME_STACK,
        deterministic: bool = True,
        use_recurrent_state: bool = True,
    ) -> None:
        self.frame_stack_size = int(frame_stack)
        self.deterministic = bool(deterministic)
        self.use_recurrent_state = bool(use_recurrent_state)
        self.checkpoint_path = Path(checkpoint) if checkpoint is not None else None
        self.card_name_by_id: dict[int, str] = dict(Validators.CARD_NAME_BY_ID)
        self.card_is_spell_by_id: dict[int, bool] = _load_card_spell_map()

        if model is None:
            from ml.league_model import build_model

            try:
                model = build_model(variant=variant)
            except TypeError:
                model = build_model()

        if self.checkpoint_path is not None:
            _load_checkpoint_into_model(model, self.checkpoint_path)

        self.model: nn.Module = model.cpu()
        self.model.eval()

        self.history = RollingFrameStack(frame_stack=self.frame_stack_size)
        self._hidden: torch.Tensor | None = None
        self._rng = np.random.default_rng(0)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def reset(self) -> None:
        """Clear rolling spatial frame history and any recurrent hidden state."""
        self.history.reset()
        self._hidden = None
        reset_fn = getattr(self.model, "reset_hidden", None)
        if callable(reset_fn):
            reset_fn()

    def _run_model(
        self,
        stacked_spatial: np.ndarray,
        global_vector: np.ndarray,
        legal_card_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray, float, float]:
        """Run CPU forward pass and return raw card logits, per-slot zone logits, default zone logits, win_logit, enemy_elixir."""
        spatial_t = torch.from_numpy(np.ascontiguousarray(stacked_spatial, dtype=np.float32)).unsqueeze(0)
        global_t = torch.from_numpy(np.ascontiguousarray(global_vector, dtype=np.float32)).unsqueeze(0)

        has_factored_api = callable(getattr(self.model, "encode", None)) and callable(
            getattr(self.model, "decode_zone_logits", None)
        )

        with torch.inference_mode():
            if has_factored_api:
                encoded = self.model.encode(
                    spatial_t,
                    global_t,
                    hidden=self._hidden if self.use_recurrent_state else None,
                )
                if self.use_recurrent_state and encoded.get("hidden") is not None:
                    self._hidden = encoded["hidden"].detach()

                ctx = encoded["ctx"]
                card_logits_t = encoded["card_logits"]
                win_logit_t = self.model.win_head(ctx)
                enemy_elixir_t = 10.0 * torch.sigmoid(self.model.enemy_elixir_head(ctx))

                playable_slots = [s for s in range(1, NUM_CARD_CHOICES) if int(legal_card_mask[s]) == 1]
                zone_by_slot: dict[int, np.ndarray] = {}
                if playable_slots:
                    # Batch all legal hand slots into one decode call for low CPU latency.
                    k = len(playable_slots)
                    batched_encoded = {
                        "ctx": ctx.expand(k, -1),
                        "slot_embs": encoded["slot_embs"].expand(k, -1, -1),
                        "card_logits": card_logits_t.expand(k, -1),
                        "spatial_map": (
                            encoded["spatial_map"].expand(k, -1, -1, -1)
                            if encoded.get("spatial_map") is not None
                            else None
                        ),
                    }
                    slot_tensor = torch.tensor(playable_slots, dtype=torch.long)
                    z_batch = self.model.decode_zone_logits(batched_encoded, card_choice=slot_tensor)
                    z_np = z_batch.cpu().numpy().reshape(k, TACTICAL_ROWS, TACTICAL_COLS)
                    for idx, slot_i in enumerate(playable_slots):
                        zone_by_slot[slot_i] = z_np[idx]
                    default_zone = z_np[0]
                else:
                    z_default = self.model.decode_zone_logits(encoded, card_choice=None)
                    default_zone = z_default.cpu().numpy().reshape(TACTICAL_ROWS, TACTICAL_COLS)

                card_logits = card_logits_t.squeeze(0).cpu().numpy().astype(np.float64, copy=False)
                win_logit = float(win_logit_t.reshape(-1)[0].item())
                enemy_elixir = float(enemy_elixir_t.reshape(-1)[0].item())
                return card_logits, zone_by_slot, default_zone, win_logit, enemy_elixir

            out = self.model(spatial_t, global_t)
            if not isinstance(out, dict):
                raise RuntimeError("model.forward() must return a dict")
            card_logits = out["card_logits"].reshape(-1).cpu().numpy().astype(np.float64, copy=False)
            raw_zone = out["zone_logits"].cpu().numpy().astype(np.float64, copy=False)
            if raw_zone.ndim == 3 and raw_zone.shape[1] == NUM_CARD_CHOICES:
                zone_by_slot = {
                    s: raw_zone[0, s].reshape(TACTICAL_ROWS, TACTICAL_COLS) for s in range(1, NUM_CARD_CHOICES)
                }
                default_zone = raw_zone[0, 0].reshape(TACTICAL_ROWS, TACTICAL_COLS)
            else:
                default_zone = raw_zone.reshape(TACTICAL_ROWS, TACTICAL_COLS)
                zone_by_slot = {s: default_zone for s in range(1, NUM_CARD_CHOICES)}
            win_logit = float(out["win_logit"].reshape(-1)[0].item())
            enemy_elixir = float(out["enemy_elixir"].reshape(-1)[0].item())
            return card_logits, zone_by_slot, default_zone, win_logit, enemy_elixir

    def infer(self, raw_state_msg: Any) -> dict[str, Any]:
        """Validate incoming ``vision_to_policy`` message and return validated policy output."""
        frame = Validators.validate_state_message(raw_state_msg)
        return self.infer_frame(frame)

    def infer_frame(self, frame: StateFrame) -> dict[str, Any]:
        """Run masked policy inference on a validated ``StateFrame``."""
        stacked = self.history.push(frame.spatial_grid)
        t0 = time.perf_counter()

        card_logits, zone_by_slot, default_zone, win_logit, raw_enemy_elixir = self._run_model(
            stacked,
            frame.global_vector,
            frame.legal_card_mask,
        )

        # Mask illegal card slots to -1e9. Slot 0 (wait_noop) is always legal.
        card_mask = frame.legal_card_mask.astype(bool, copy=True)
        card_mask[0] = True
        masked_card_logits = np.where(card_mask, card_logits, MASK_NEG_INF)
        card_probs = _softmax_np(masked_card_logits)

        if self.deterministic:
            chosen_slot = int(np.argmax(masked_card_logits))
        else:
            chosen_slot = int(self._rng.choice(NUM_CARD_CHOICES, p=card_probs))

        hand_ids = [int(round(float(v))) for v in frame.global_vector[Validators.G_HAND_IDS]]
        tile_mask_bool = frame.legal_tile_mask.astype(bool)
        has_any_troop_tile = bool(np.any(tile_mask_bool))

        # Compute masked zone distributions for each legal hand slot.
        zone_probs_by_slot: dict[int, np.ndarray] = {}
        top_candidates: list[tuple[float, str, int, int]] = []

        for slot_i in range(1, NUM_CARD_CHOICES):
            if not card_mask[slot_i]:
                continue
            card_id = hand_ids[slot_i - 1]
            card_name = self.card_name_by_id.get(card_id)
            if card_name is None:
                continue
            is_spell = self.card_is_spell_by_id.get(card_id, False)
            if not is_spell and not has_any_troop_tile:
                continue

            z_logits = zone_by_slot.get(slot_i, default_zone)
            if is_spell:
                z_masked = z_logits
            else:
                z_masked = np.where(tile_mask_bool, z_logits, MASK_NEG_INF)
            z_probs = _softmax_np(z_masked.reshape(-1)).reshape(TACTICAL_ROWS, TACTICAL_COLS)
            zone_probs_by_slot[slot_i] = z_probs

            best_flat = int(np.argmax(z_probs.reshape(-1)))
            best_r, best_c = divmod(best_flat, TACTICAL_COLS)
            joint_prob = float(card_probs[slot_i] * z_probs[best_r, best_c])
            top_candidates.append((joint_prob, card_name, best_r, best_c))

        # If chosen slot is a non-spell with zero legal placement tiles, fall back to wait_noop.
        if chosen_slot > 0 and chosen_slot not in zone_probs_by_slot:
            chosen_slot = 0

        if chosen_slot > 0:
            chosen_probs = zone_probs_by_slot[chosen_slot]
            if self.deterministic:
                best_flat = int(np.argmax(chosen_probs.reshape(-1)))
            else:
                best_flat = int(self._rng.choice(NUM_ZONES, p=chosen_probs.reshape(-1)))
            row, col = divmod(best_flat, TACTICAL_COLS)
            action_zone_xy = [int(row), int(col)]
            heatmap = chosen_probs
        else:
            action_zone_xy = [0, 0]
            if zone_probs_by_slot:
                best_playable = max(zone_probs_by_slot, key=lambda s: float(card_probs[s]))
                heatmap = zone_probs_by_slot[best_playable]
            else:
                z_fallback = np.where(tile_mask_bool, default_zone, MASK_NEG_INF) if has_any_troop_tile else default_zone
                heatmap = _softmax_np(z_fallback.reshape(-1)).reshape(TACTICAL_ROWS, TACTICAL_COLS)

        heatmap_clean = np.clip(heatmap, 0.0, 1.0)
        top_candidates.sort(key=lambda item: item[0], reverse=True)
        top3_plays = [
            {
                "card": name,
                "zone": [int(r), int(c)],
                "prob": float(min(1.0, max(0.0, prob))),
            }
            for prob, name, r, c in top_candidates[:3]
        ]

        win_prob = float(min(1.0, max(0.0, _sigmoid_scalar(win_logit))))
        est_enemy_elixir = float(min(10.0, max(0.0, raw_enemy_elixir)))
        inference_ms = float(max(0.0, (time.perf_counter() - t0) * 1000.0))

        action_msg = {
            "schema_version": Validators.SCHEMA_VERSION,
            "timestamp_ms": int(frame.timestamp_ms),
            "action_card_slot": int(chosen_slot),
            "action_zone_xy": action_zone_xy,
            "heatmap_8x12": heatmap_clean.tolist(),
            "top3_plays": top3_plays,
            "win_prob": win_prob,
            "est_enemy_elixir": est_enemy_elixir,
            "inference_ms": inference_ms,
        }
        return Validators.validate_action_message(action_msg)


async def _serve_ws(engine: PolicyEngine, host: str, port: int) -> None:
    from websockets.asyncio.server import serve

    from serve.ws_security import WS_MAX_SIZE, allowed_origins

    async def handler(ws):
        async for raw in ws:
            try:
                out = engine.infer(raw)
                await ws.send(json.dumps(out))
            except ContractError as exc:
                await ws.send(json.dumps({"error": "contract_error", "detail": str(exc)}))
            except Exception as exc:
                logger.debug("inference failed", exc_info=True)
                await ws.send(json.dumps({"error": type(exc).__name__, "detail": str(exc)}))

    async with serve(handler, host, port, origins=allowed_origins(), max_size=WS_MAX_SIZE):
        print(
            f"[policy_server] listening on ws://{host}:{port} "
            f"(params={engine.parameter_count}, frame_stack={engine.frame_stack_size})",
            flush=True,
        )
        await asyncio.Future()


def run_self_test(
    *,
    checkpoint: Path | None = None,
    variant: str = "final",
    frame_stack: int = DEFAULT_FRAME_STACK,
    frames: int = 12,
) -> dict[str, Any]:
    """Run an end-to-end CPU self-test with validated mock frames."""
    from serve.mock_publisher import MockStatePublisher

    engine = PolicyEngine(
        checkpoint=checkpoint,
        variant=variant,
        frame_stack=frame_stack,
        deterministic=True,
    )
    latencies: list[float] = []
    last_out: dict[str, Any] | None = None
    for idx in range(frames):
        state_msg = MockStatePublisher.state_message(index=idx, seed=0)
        last_out = engine.infer(state_msg)
        latencies.append(float(last_out["inference_ms"]))

    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    mean_ms = float(np.mean(latencies)) if latencies else 0.0
    summary = {
        "status": "ok",
        "frames": frames,
        "parameters": engine.parameter_count,
        "frame_stack": engine.frame_stack_size,
        "mean_inference_ms": round(mean_ms, 3),
        "p95_inference_ms": round(p95, 3),
        "last_action_slot": last_out["action_card_slot"] if last_out else 0,
        "last_action_zone_xy": last_out["action_zone_xy"] if last_out else [0, 0],
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local CPU policy inference server for Clash AI.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="optional .pt checkpoint path")
    parser.add_argument("--variant", default="final", help="model variant passed to ml.league_model.build_model")
    parser.add_argument("--frame-stack", type=int, default=DEFAULT_FRAME_STACK, help="spatial history depth (1 or 4)")
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    parser.add_argument("--self-test", action="store_true", help="run CPU self-test and exit")
    parser.add_argument("--frames", type=int, default=12, help="number of frames for --self-test")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)

    from serve.preflight import missing_model

    problem = missing_model(args.checkpoint)
    if problem:
        print(f"[policy_server] {problem}", file=sys.stderr)
        return 2

    if args.self_test:
        summary = run_self_test(
            checkpoint=args.checkpoint,
            variant=args.variant,
            frame_stack=args.frame_stack,
            frames=args.frames,
        )
        print(json.dumps(summary), flush=True)
        return 0

    engine = PolicyEngine(
        checkpoint=args.checkpoint,
        variant=args.variant,
        frame_stack=args.frame_stack,
        deterministic=not args.stochastic,
    )
    try:
        asyncio.run(_serve_ws(engine, args.host, args.port))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
