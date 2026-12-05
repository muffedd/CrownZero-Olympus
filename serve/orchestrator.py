"""2 Hz decision loop with a one-click switch between the USB phone and the local simulator.

    python -m serve.orchestrator --source usb_phone            # dry run: prints what it would tap
    python -m serve.orchestrator --source usb_phone --live     # real taps, only through vision/adb_executor.py
    python -m serve.orchestrator --switch local_sim            # switch a running orchestrator

Each tick: read a state, publish it on ws://127.0.0.1:8765, wait for the policy server's action for exactly that state
(ws://127.0.0.1:8766), hand it to the source. The dashboard switches by sending {"source": "local_sim"} to port 8765.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import threading
import time

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import broadcast, serve
from websockets.exceptions import WebSocketException

from contracts.validators import (
    DECISION_HZ, VALID_SOURCES, ContractError, StateFrame, encode_state_message, validate_action_message,
)
from serve.watchdogs import FrameFallback
from serve.ws_security import WS_MAX_SIZE, allowed_origins

logger = logging.getLogger(__name__)

HOST, STATE_PORT = "127.0.0.1", 8765
ACTION_URL = "ws://127.0.0.1:8766"
ACTION_WAIT_S = 0.25     # no action by then = no play this tick
RETRY_S = 2.0            # pause between attempts to start a source, e.g. until the phone is plugged in
MAX_STALE_S = 2.0        # after this a frozen source publishes nothing
# Browsers may only connect from the dashboard dev/preview servers; None = non-browser clients.
ORIGINS = allowed_origins()


class PhoneSource:
    """State source and action sink for a real phone over adb (screen capture in, taps out)."""

    left = 0  # match timer at the last readable frame

    def __init__(self, live: bool):
        from vision import adb_executor
        from vision.phone_capture import PhoneCapture
        from vision.state_extractor import Extractor, message
        self.new_extractor, self.message, self.executor, self.live = Extractor, message, adb_executor, live
        self.screen = tuple(adb_executor.screen_size())
        self.state = None
        self.cap, self.ex, self.misses, self.in_match = PhoneCapture(), Extractor(), 0, False

    def read(self) -> dict:
        """Capture one frame and return a state message, or {} when no readable match frame is available."""
        # FrameFallback abandons a read that runs past its budget, but the worker thread keeps going. Without this
        # guard the next tick starts a second read that races it on self.ex / self.left / self.state / self.misses.
        busy = self.__dict__.setdefault("_busy", threading.Lock())
        if not busy.acquire(blocking=False):
            raise TimeoutError("previous phone read still running")
        try:
            return self._read()
        finally:
            busy.release()

    def _read(self) -> dict:
        im, ts, stale = self.cap.get(timeout=0.1)  # leaves room for extraction inside the 150 ms budget
        if stale:
            raise TimeoutError("no new phone frame")
        from vision.state_extractor import MATCH_S
        state = self.ex(im)
        # next match; overtime starts at 2:00 or less, and a timer above the match length is a misread
        if state and self.left and max(120, self.left + 30) < state["time_left"] <= MATCH_S:
            self.ex = self.new_extractor()
            state = self.ex(im)
        self.left = state["time_left"] if state else self.left
        self.state = state
        self.misses = 0 if state else self.misses + 1
        if self.misses == 10:  # 5 s without a match timer: the next match starts clean
            self.ex, self.left = self.new_extractor(), 0
        self.in_match = state is not None
        return self.message(state, ts) if state else {}

    def act(self, action: dict | None) -> bool:
        """Tap the chosen card and zone (dry run unless live). Return True if a play was sent."""
        if not action or action["action_card_slot"] == 0:
            return False
        move = self.executor.from_message(action)
        why = self.executor.refusal(self.state, *move)  # this tick's own extraction, so no second screenshot
        if why:
            print(f"[orchestrator] REFUSED {move}: {why}", flush=True)
            return False
        (x1, y1), (x2, y2) = self.executor.taps(*move, *self.screen)
        w, h = int(self.screen[0]), int(self.screen[1])
        coords = [int(x1), int(y1), int(x2), int(y2)]
        if not (0 <= coords[0] <= w and 0 <= coords[1] <= h and 0 <= coords[2] <= w and 0 <= coords[3] <= h):
            raise ValueError(f"tap coordinates out of screen bounds {self.screen}: {coords}")
        cmd = f"input tap {coords[0]} {coords[1]}; sleep 0.15; input tap {coords[2]} {coords[3]}"  # the pause lets the card selection register
        print(f"[orchestrator] {'LIVE' if self.live else 'DRY-RUN'} {move}: adb shell '{cmd}'", flush=True)
        if self.live:
            subprocess.run(["adb", "shell", cmd], check=True, timeout=2)
        return True

    def close(self) -> None:
        """Release the phone capture."""
        self.cap.close()


class SimSource:
    """State source and action sink backed by the local simulator (no phone)."""

    in_match = True

    def __init__(self, live: bool = False):
        self.env = make_sim_env()
        self.obs, _ = self.env.reset()

    def read(self) -> dict:
        """Return the simulator's current observation as a state message."""
        grid = np.asarray(self.obs["spatial_grid"], np.float32)
        glob = np.asarray(self.obs["global_vector"], np.float32)
        return encode_state_message(StateFrame(
            int(time.time() * 1000), "local_sim", grid, glob, self.obs["legal_card_mask"], self.obs["legal_tile_mask"]))

    def act(self, action: dict | None) -> bool:
        """Step the simulator with the action (wait if None). Return True if a legal play was made."""
        a = action or {"action_card_slot": 0, "action_zone_xy": [0, 0]}
        self.obs, _, terminated, truncated, info = self.env.step({k: a[k] for k in ("action_card_slot", "action_zone_xy")})
        if terminated or truncated:
            self.obs, _ = self.env.reset()
        return bool(a["action_card_slot"]) and not info.get("illegal")

    def close(self) -> None:
        """Close the simulator environment."""
        self.env.close()


def make_sim_env():
    """Build the simulator environment used by SimSource."""
    from sim.env_wrapper import ClashEnv
    return ClashEnv()  # the opponent always waits; pass one here for a livelier demo


SOURCES = {"usb_phone": PhoneSource, "local_sim": SimSource}
if set(SOURCES) != VALID_SOURCES:
    raise RuntimeError(f"sources {sorted(SOURCES)} do not match the contract's {sorted(VALID_SOURCES)}")


class Orchestrator:
    """Publishes state frames from the chosen source to clients and applies the actions that come back."""

    def __init__(self, source: str, live: bool = False, sources=SOURCES, port: int = STATE_PORT, action_url: str = ACTION_URL):
        self.wanted, self.live, self.sources, self.port, self.action_url = source, live, sources, port, action_url
        self.current: str | None = None
        self.clients: set = set()
        self.pending: dict[int, asyncio.Future] = {}
        self.plays = self.ticks = 0

    async def _client(self, ws):
        self.clients.add(ws)
        try:
            async for raw in ws:
                try:
                    payload = json.loads(raw)
                    if not isinstance(payload, dict):
                        raise TypeError("control payload must be a JSON object")
                    wanted = payload["source"]
                    if not isinstance(wanted, str) or wanted not in self.sources:
                        raise ValueError(wanted)
                except (ValueError, KeyError, TypeError) as e:
                    print(f"[orchestrator] ignored control message: {e!r}", flush=True)
                    continue
                self.wanted = wanted
        except WebSocketException as exc:
            logger.debug("client websocket disconnected: %s", exc)
        finally:
            self.clients.discard(ws)

    async def _actions(self):
        while True:
            try:
                async with connect(self.action_url, max_size=WS_MAX_SIZE) as ws:
                    async for raw in ws:
                        try:
                            action = validate_action_message(raw)
                        except ContractError as e:
                            print(f"[orchestrator] bad action: {e}", flush=True)
                            continue
                        fut = self.pending.get(action["timestamp_ms"])  # late or unknown actions are dropped
                        if fut and not fut.done():
                            fut.set_result(action)
            except (OSError, WebSocketException) as exc:
                logger.debug("action feed connection lost (%s); retrying", exc)
            await asyncio.sleep(0.25)

    async def _tick(self, source, fallback: FrameFallback) -> None:
        got = await fallback.next_frame(lambda: asyncio.to_thread(source.read))
        frame = got.frame
        if not source.in_match:
            fallback.last_valid = None
            return
        if frame is None or (got.stale and time.time() * 1000 - frame.timestamp_ms > MAX_STALE_S * 1000):
            if not got.reason.startswith("source_error: TimeoutError"):
                print(f"[orchestrator] no usable state: {got.reason}", flush=True)
            return
        self.ticks += 1
        fut = self.pending[frame.timestamp_ms] = asyncio.get_running_loop().create_future()
        try:
            broadcast(self.clients, json.dumps(encode_state_message(frame)))
            action = None
            try:
                action = await asyncio.wait_for(fut, ACTION_WAIT_S)
            except asyncio.TimeoutError:
                pass
        finally:
            del self.pending[frame.timestamp_ms]
        if got.stale:  # the UI still gets a reading, but never act twice on one state
            return
        self.plays += await asyncio.to_thread(source.act, action)

    async def run(self) -> None:
        """Serve clients and run the read, publish and act loop until cancelled."""
        source, retry_at, receiver = None, 0.0, asyncio.create_task(self._actions())
        start_errors: dict[str, str] = {}  # last start failure per source, printed once until it changes
        try:
            async with serve(self._client, HOST, self.port, origins=ORIGINS, max_size=WS_MAX_SIZE):
                next_t = time.monotonic()
                while True:
                    if self.wanted != self.current or not source and time.monotonic() >= retry_at:
                        name = self.wanted
                        if source:
                            await asyncio.to_thread(source.close)
                            source = None
                        try:
                            source = await asyncio.to_thread(self.sources[name], self.live)
                        except Exception as e:  # e.g. simulator missing: keep serving so a switch back works
                            if start_errors.get(name) != repr(e):
                                start_errors[name] = repr(e)
                                print(f"[orchestrator] cannot start {name}, retrying every {RETRY_S:g} s: {e!r}", flush=True)
                            retry_at = time.monotonic() + RETRY_S
                        self.current, fallback = name, FrameFallback()
                        if source:
                            start_errors.pop(name, None)
                            print(f"[orchestrator] source={name} taps={'LIVE' if self.live else 'dry-run'}", flush=True)
                    if source:
                        try:
                            await self._tick(source, fallback)
                        except Exception as e:  # one bad tick (refused tap, adb hiccup) must not end the match
                            print(f"[orchestrator] tick failed: {type(e).__name__}: {e}", flush=True)
                    next_t = max(next_t + 1 / DECISION_HZ, time.monotonic())
                    await asyncio.sleep(next_t - time.monotonic())
        finally:
            receiver.cancel()
            if source:
                source.close()


async def switch(name: str, port: int) -> None:
    """Ask a running orchestrator on this machine to change its state source."""
    async with connect(f"ws://{HOST}:{port}", max_size=WS_MAX_SIZE) as ws:
        await ws.send(json.dumps({"source": name}))


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=sorted(SOURCES), default="usb_phone")
    p.add_argument("--live", action="store_true", help="really tap the phone (default: dry run)")
    p.add_argument("--switch", choices=sorted(SOURCES), help="tell a running orchestrator to change source, then exit")
    p.add_argument("--port", type=int, default=STATE_PORT)
    a = p.parse_args()
    try:
        asyncio.run(switch(a.switch, a.port) if a.switch else Orchestrator(a.source, a.live, port=a.port).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
