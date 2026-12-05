"""Record full live phone observations (incl. spatial grid) to states.npz for ml/finetune_live.py.

    python scripts/live_state_recorder.py data/live_capture/session_YYYYMMDD_HHMMSS

Connects to the orchestrator broadcast (ws://127.0.0.1:8765), keeps fresh (non-stale) usb_phone
frames, assigns episode ids (gap > 5 s or match-clock reset), and atomically rewrites
<out>/states.npz every FLUSH_EVERY frames and on exit.

The policy's own actions are stored as policy_card_slot / policy_zone_idx (NOT action_*), so the
calibrator runs in self-distillation mode instead of imitating the frozen model's own choices.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from contracts.frame_validators import Validators  # noqa: E402

FLUSH_EVERY = 50
TACTICAL_COLS = 12


class Recorder:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, list] = {k: [] for k in (
            "spatial_grid", "global_vector", "legal_card_mask", "legal_tile_mask",
            "timestamps", "episode_id", "policy_card_slot", "policy_zone_idx", "win_prob")}
        self.ep = 0
        self.last_ts: float | None = None
        self.last_clock: float | None = None
        self.dirty = 0

    def add(self, m: dict) -> None:
        meta = m.get("meta", {})
        if meta.get("stale") or meta.get("source") != "usb_phone":
            return
        v, p = m["vision_to_policy"], m["policy_to_executor_and_ui"]
        grid = Validators.decode_array_b64(v["spatial_grid_b64"], Validators.SPATIAL_SHAPE, "float32", "spatial_grid_b64")
        tile = Validators.decode_array_b64(v["legal_tile_mask_b64"], Validators.TILE_MASK_SHAPE, "uint8", "legal_tile_mask_b64")
        gv = np.asarray(v["global_vector"], np.float32)
        ts = float(v["timestamp_ms"])
        clock = float(gv[1])
        if self.last_ts is not None and (ts - self.last_ts > 5000.0 or clock + 0.02 < (self.last_clock or 0.0)):
            self.ep += 1
        self.last_ts, self.last_clock = ts, clock
        zx = p.get("action_zone_xy") or [0, 0]
        r = self.rows
        r["spatial_grid"].append(grid.copy())
        r["global_vector"].append(gv)
        r["legal_card_mask"].append(np.asarray(v["legal_card_mask"], np.uint8))
        r["legal_tile_mask"].append(tile.copy())
        r["timestamps"].append(ts)
        r["episode_id"].append(self.ep)
        r["policy_card_slot"].append(int(p.get("action_card_slot", 0)))
        r["policy_zone_idx"].append(int(zx[0]) * TACTICAL_COLS + int(zx[1]))
        r["win_prob"].append(float(p.get("win_prob", 0.5)))
        self.dirty += 1
        if self.dirty >= FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        n = len(self.rows["timestamps"])
        if n == 0:
            return
        dst = self.out_dir / "states.npz"
        tmp = self.out_dir / "states.tmp.npz"
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in self.rows.items()})
        os.replace(tmp, dst)
        self.dirty = 0
        print(f"[recorder] {n} frames, {self.ep + 1} episodes -> {dst}", flush=True)


async def main(out_dir: Path) -> None:
    rec = Recorder(out_dir)
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda *_: stop.set())
        except (ValueError, OSError):
            pass
    try:
        while not stop.is_set():
            try:
                async with websockets.connect("ws://127.0.0.1:8765", max_size=2**22) as ws:
                    while not stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        m = json.loads(raw)
                        if "meta" in m and "vision_to_policy" in m:
                            try:
                                rec.add(m)
                            except Exception as e:  # malformed frame: skip, keep recording
                                print("[recorder] skip frame:", e, flush=True)
            except Exception as e:
                print("[recorder] reconnect:", e, flush=True)
                await asyncio.sleep(1)
    finally:
        rec.flush()


if __name__ == "__main__":
    default = REPO_ROOT / "data" / "live_capture" / time.strftime("session_%Y%m%d_%H%M%S")
    asyncio.run(main(Path(sys.argv[1]) if len(sys.argv) > 1 else default))
