"""Deterministic mock frames on ws://127.0.0.1:8765 at the schema decision rate.

Each text frame is JSON with two objects that already passed validation:
vision_to_policy and policy_to_executor_and_ui.

    python -m serve.mock_publisher
    python -m serve.mock_publisher --seed 7 --hz 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import StateFrame, Validators  # noqa: E402


class MockStatePublisher:
    """Pure function of (index, seed) for the payload. The socket only delivers it."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, hz: float | None = None, seed: int = 0):
        if hz is not None and hz <= 0:
            raise ValueError("hz must be positive")
        self.host = host
        self.port = port
        self.hz = float(Validators.DECISION_HZ if hz is None else hz)
        self.seed = seed

    @staticmethod
    def state_frame(index: int, seed: int = 0) -> StateFrame:
        rng = np.random.default_rng([seed, index])
        period_ms = 1000 // Validators.DECISION_HZ
        t_ms = index * period_ms
        match_len_s = 180.0

        grid = np.zeros(Validators.SPATIAL_SHAPE, dtype=np.float32)
        occupied = rng.random((12,) + Validators.SPATIAL_SHAPE[1:]) < 0.04
        grid[:12] = np.where(occupied, rng.uniform(0.1, 1.0, size=occupied.shape), np.float32(0.0))
        hp = max(0.0, 1.0 - index / 2000.0)
        for row, col in ((1, 2), (1, 9), (0, 5), (14, 2), (14, 9), (15, 5)):
            grid[12, row, col] = hp
        grid[Validators.PLACEMENT_CHANNEL, Validators.SPATIAL_SHAPE[1] // 2 :, :] = 1.0

        start = (index // 4) % Validators.NUM_CARDS
        hand = [(start + k) % Validators.NUM_CARDS for k in range(4)]
        elixir = float((index % 21) / 2.0)
        gvec = np.zeros(Validators.GLOBAL_SHAPE, dtype=np.float32)
        gvec[Validators.G_ELIXIR] = elixir / 10.0
        gvec[Validators.G_TIME] = min(1.0, (t_ms / 1000.0) / match_len_s)
        gvec[Validators.G_DOUBLE] = 1.0 if t_ms / 1000.0 >= 120.0 else 0.0
        gvec[Validators.G_OVERTIME] = 1.0 if t_ms / 1000.0 >= match_len_s else 0.0
        gvec[Validators.G_HAND_IDS] = hand
        gvec[Validators.G_HAND_COSTS] = [Validators.CARD_COSTS[c] / 10.0 for c in hand]
        gvec[Validators.G_NEXT_CARD] = (start + 4) % Validators.NUM_CARDS
        gvec[Validators.G_KING_HP] = hp
        gvec[Validators.G_ELAPSED] = float(rng.random())

        tile_mask = np.zeros(Validators.TILE_MASK_SHAPE, dtype=np.uint8)
        tile_mask[Validators.TILE_MASK_SHAPE[0] // 2 :, :] = 1
        return StateFrame(
            timestamp_ms=t_ms,
            source="local_sim",
            spatial_grid=grid,
            global_vector=gvec,
            legal_card_mask=Validators.expected_card_mask(gvec),
            legal_tile_mask=tile_mask,
        )

    @staticmethod
    def state_message(index: int, seed: int = 0) -> dict:
        return Validators.encode_state_message(MockStatePublisher.state_frame(index, seed))

    @staticmethod
    def policy_message(index: int, seed: int = 0) -> dict:
        frame = MockStatePublisher.state_frame(index, seed)
        return MockStatePublisher.policy_from_frame(frame, index, seed)

    @staticmethod
    def policy_from_frame(frame: StateFrame, index: int, seed: int = 0) -> dict:
        legal = [i for i, bit in enumerate(frame.legal_card_mask.tolist()) if bit]
        slot = int(legal[index % len(legal)])
        row = 4 + (index % 4)
        col = index % Validators.TILE_MASK_SHAPE[1]
        heat = np.zeros(Validators.TILE_MASK_SHAPE, dtype=np.float64)
        heat[row, col] = 1.0
        names = [Validators.CARD_NAME_BY_ID[i] for i in range(Validators.NUM_CARDS)]
        plays = []
        for n in range(3):
            plays.append(
                {
                    "card": names[(index + n) % len(names)],
                    "zone": [int(row), int((col + n) % Validators.TILE_MASK_SHAPE[1])],
                    "prob": float(1.0 / (n + 2)),
                }
            )
        msg = {
            "schema_version": Validators.SCHEMA_VERSION,
            "timestamp_ms": int(frame.timestamp_ms),
            "action_card_slot": slot,
            "action_zone_xy": [int(row), int(col)],
            "heatmap_8x12": heat.tolist(),
            "top3_plays": plays,
            "win_prob": float(((index + seed) % 101) / 100.0),
            "est_enemy_elixir": float(((index + seed) % 21) / 2.0),
            "inference_ms": 1.0 + (index % 10) * 0.1,
        }
        return Validators.validate_action_message(msg)

    @staticmethod
    def message(index: int, seed: int = 0) -> dict:
        frame = MockStatePublisher.state_frame(index, seed)
        return {
            "vision_to_policy": Validators.encode_state_message(frame),
            "policy_to_executor_and_ui": MockStatePublisher.policy_from_frame(frame, index, seed),
        }

    async def run(self, max_frames: int | None = None) -> None:
        """Broadcast validated frames to every connected client at ``hz``."""
        from websockets.asyncio.server import broadcast, serve

        from serve.ws_security import WS_MAX_SIZE, allowed_origins

        clients: set = set()

        async def handler(ws):
            clients.add(ws)
            try:
                await ws.wait_closed()
            finally:
                clients.discard(ws)

        period = 1.0 / self.hz
        async with serve(handler, self.host, self.port, origins=allowed_origins(), max_size=WS_MAX_SIZE):
            print(f"[mock] publishing on ws://{self.host}:{self.port} at {self.hz} Hz (seed={self.seed})", flush=True)
            index = 0
            next_tick = time.monotonic()
            while max_frames is None or index < max_frames:
                if clients:
                    broadcast(list(clients), json.dumps(self.message(index, self.seed)))
                index += 1
                next_tick += period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Publish deterministic mock state frames on a local WebSocket.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hz", type=float, default=Validators.DECISION_HZ)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)
    publisher = MockStatePublisher(args.host, args.port, args.hz, args.seed)
    try:
        asyncio.run(publisher.run(args.max_frames))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
