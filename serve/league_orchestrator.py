"""Live 2 Hz serving orchestrator with 1-click source failover and WebSocket broadcast.

Connects a selectable state source (``local_sim``, ``usb_phone``, or ``mock``),
a 150 ms ``FrameFallback`` guard, ``PolicyEngine`` CPU inference, safe ADB action
dispatch (dry-run by default), and a non-blocking WebSocket broadcast hub on
``ws://127.0.0.1:8765`` compatible with ``ui/dashboard/src/feed.js``.

CLI usage:
    python -m serve.league_orchestrator --source local_sim
    python -m serve.league_orchestrator --source mock --port 8765
    python -m serve.league_orchestrator --source usb_phone --live-adb --checkpoint path/to/model.pt
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import Validators  # noqa: E402
from serve.league_policy_server import DEFAULT_FRAME_STACK, PolicyEngine  # noqa: E402
from serve.league_watchdogs import FRAME_TIMEOUT_S, FrameFallback  # noqa: E402

VALID_SOURCES = ("local_sim", "usb_phone", "mock")
PHONE_FRAME_TIMEOUT_S = 0.40  # watchdog budget per tick for the phone (grab + extract), inside the 500 ms tick
PHONE_CAPTURE_WAIT_S = 0.05  # the phone streams ~60 fps, so a new frame is never more than ~17 ms away
SOURCE_ALIASES = {
    "sim": "local_sim",
    "local_sim": "local_sim",
    "phone": "usb_phone",
    "usb_phone": "usb_phone",
    "mock": "mock",
}


def canonicalize_source_name(name: str) -> str:
    """Map a source name or alias (for example ``phone`` or ``sim``) to its canonical name, or raise ValueError."""
    key = str(name).strip().lower()
    if key not in SOURCE_ALIASES:
        raise ValueError(f"unsupported source {name!r}; expected one of {list(VALID_SOURCES)}")
    return SOURCE_ALIASES[key]


class StateSource(Protocol):
    """Protocol implemented by runtime state providers."""

    name: str

    async def next_state_message(self) -> dict[str, Any]: ...

    def on_action(self, action_msg: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


class MockStateSource:
    """Deterministic state provider backed by ``serve.mock_publisher``."""

    name = "mock"

    def __init__(self, seed: int = 0) -> None:
        from serve.mock_publisher import MockStatePublisher

        self._publisher = MockStatePublisher
        self._seed = int(seed)
        self._index = 0

    async def next_state_message(self) -> dict[str, Any]:
        msg = self._publisher.state_message(index=self._index, seed=self._seed)
        self._index += 1
        return msg

    def on_action(self, action_msg: dict[str, Any]) -> None:
        return None

    def close(self) -> None:
        return None


class LocalSimStateSource:
    """State provider backed by ``sim.league_env.ClashRoyaleEnv``."""

    name = "local_sim"

    def __init__(self, seed: int | None = None) -> None:
        from sim.league_env import ClashRoyaleEnv

        self._env_cls = ClashRoyaleEnv
        self._env = ClashRoyaleEnv(seed=seed)
        self._obs, _ = self._env.reset(seed=seed)
        self._pending_action: dict[str, Any] | None = None
        self._step_counter = 0
        self._period_ms = 1000 // Validators.DECISION_HZ

    async def next_state_message(self) -> dict[str, Any]:
        if self._pending_action is not None:
            action = self._pending_action
            self._pending_action = None
            obs, _reward, terminated, truncated, _info = self._env.step(action)
            if terminated or truncated:
                obs, _ = self._env.reset()
            self._obs = obs
        ts_ms = self._step_counter * self._period_ms
        self._step_counter += 1
        return self._env_cls.to_state_message(self._obs, timestamp_ms=ts_ms, source="local_sim")

    def on_action(self, action_msg: dict[str, Any]) -> None:
        self._pending_action = {
            "action_card_slot": int(action_msg["action_card_slot"]),
            "action_zone_xy": [int(action_msg["action_zone_xy"][0]), int(action_msg["action_zone_xy"][1])],
        }

    def close(self) -> None:
        self._env.close()


class UsbPhoneStateSource:
    """Live USB Android source backed by ``vision.phone_capture`` and ``vision.state_extractor``."""

    name = "usb_phone"

    def __init__(
        self,
        serial: str | None = None,
        capture_timeout_s: float = FRAME_TIMEOUT_S,
        record_video: Path | str | None = None,
    ) -> None:
        from vision.phone_capture import PhoneCapture
        from vision.state_extractor import Extractor, message as encode_vision_message

        self._capture = PhoneCapture(serial=serial)
        self._extractor = Extractor()
        self._encode = encode_vision_message
        self._capture_timeout_s = float(capture_timeout_s)
        self._last_ts_ms = 0
        self._record_video_path = Path(record_video) if record_video else None
        self._video_writer: Any = None
        self._rec_stop = False
        self._rec_thread: Any = None
        if self._record_video_path is not None:
            import threading

            # own thread at RECORD_FPS from the capture's newest frame: smooth video, never blocks the 2 Hz loop
            self._rec_thread = threading.Thread(target=self._record_loop, name="proof-video", daemon=True)
            self._rec_thread.start()

    RECORD_FPS = 10.0

    def _record_loop(self) -> None:
        last_ts = 0
        period = 1.0 / self.RECORD_FPS
        while not self._rec_stop:
            t0 = time.monotonic()
            im, ts = self._capture.peek()
            if im is not None and ts != last_ts:
                last_ts = ts
                self._write_video_frame(im)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _write_video_frame(self, im: Any) -> None:
        """Append one RGB frame to the proof video.

        ffmpeg writes a fragmented MP4 (empty moov + one fragment per keyframe), so the file stays playable even if
        the orchestrator is killed hard (run_demo's terminate() on Windows) and never gets to finalize it.
        """
        if self._record_video_path is None:
            return
        try:
            h, w = int(im.shape[0]), int(im.shape[1])
            if self._video_writer is None:
                self._record_video_path.parent.mkdir(parents=True, exist_ok=True)
                if self._record_video_path.exists():  # never overwrite an earlier proof recording
                    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self._record_video_path.stat().st_mtime))
                    self._record_video_path.rename(self._record_video_path.with_name(f"{self._record_video_path.stem}_{stamp}.mp4"))
                # wall-clock start, so scripts can cut single matches out of the continuous recording
                self._record_video_path.with_suffix(".start.json").write_text(
                    json.dumps({"start_unix": time.time(), "path": str(self._record_video_path)}), encoding="utf-8"
                )
                self._video_writer = subprocess.Popen(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-use_wallclock_as_timestamps", "1", "-i", "-",
                        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
                        "-pix_fmt", "yuv420p", "-g", "20", "-fps_mode", "vfr",
                        "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                        str(self._record_video_path),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            assert self._video_writer.stdin is not None
            self._video_writer.stdin.write(memoryview(im).cast("B") if im.flags["C_CONTIGUOUS"] else im.tobytes())
        except Exception:
            logger.debug("video frame write failed", exc_info=True)

    def _grab_and_extract(self) -> dict[str, Any]:
        im, ts_ms, _stale = self._capture.get(timeout=self._capture_timeout_s)
        if im is None:
            raise TimeoutError("no USB phone frame received")
        extracted = self._extractor(im)
        if extracted is None:
            raise ValueError("phone frame is outside an active match")
        safe_ts = max(int(ts_ms), self._last_ts_ms)
        self._last_ts_ms = safe_ts
        return self._encode(extracted, safe_ts)

    async def next_state_message(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._grab_and_extract)

    def on_action(self, action_msg: dict[str, Any]) -> None:
        return None

    def close(self) -> None:
        self._rec_stop = True
        if self._rec_thread is not None:
            self._rec_thread.join(timeout=2)
        if self._video_writer is not None:
            try:
                if self._video_writer.stdin is not None:
                    self._video_writer.stdin.close()
                self._video_writer.wait(timeout=10)
            except Exception:
                logger.debug("video writer close failed", exc_info=True)
                try:
                    self._video_writer.kill()
                except Exception:
                    pass
            self._video_writer = None
        self._capture.close()


class PersistentAdbShell:
    """One long-lived ``adb shell`` process that takes tap scripts on stdin.

    Spawning ``adb shell input tap`` twice per action costs ~110 ms per process on Windows (226 ms per card play,
    measured on the USB phone). Writing one line into an already-open shell costs ~0 ms on the host; the phone then
    runs both taps back to back (~85 ms device-side). Output is drained on a thread so the pipe never fills.
    """

    def __init__(self, adb_prefix: list[str]) -> None:
        import threading

        self._prefix = list(adb_prefix)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None

    def _ensure(self) -> subprocess.Popen[bytes]:
        import threading

        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        proc = subprocess.Popen(
            self._prefix + ["shell"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )

        def _drain(stream: Any) -> None:
            try:
                while stream.read(4096):
                    pass
            except (OSError, ValueError):
                pass

        threading.Thread(target=_drain, args=(proc.stdout,), name="adb-shell-drain", daemon=True).start()
        self._proc = proc
        return proc

    def run(self, script: str) -> None:
        """Send one shell line; never waits for the phone. Restarts the shell once if it died."""
        line = (script.strip() + "\n").encode("ascii")
        with self._lock:
            for attempt in range(2):
                proc = self._ensure()
                try:
                    assert proc.stdin is not None
                    proc.stdin.write(line)
                    proc.stdin.flush()
                    return
                except (OSError, ValueError):
                    self._kill_locked()
                    if attempt:
                        raise

    def _kill_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.kill()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def close(self) -> None:
        with self._lock:
            self._kill_locked()


class AdbActionDispatcher:
    """Maps canonical policy actions to ADB taps with safe ``--dry-run`` default.

    Live taps go through one persistent ``adb shell`` (card tap + tile tap in a single line); if that shell cannot
    be used, one combined ``adb shell "input tap ..; input tap .."`` call is the fallback (never two processes).
    """

    DEFAULT_SCREEN_DIMS = (1080, 2408)
    TAP_GAP_S = 0.05  # on-phone pause between the card tap and the tile tap so the card selection registers

    def __init__(
        self,
        *,
        live_adb: bool = False,
        serial: str | None = None,
        screen_dims: tuple[int, int] | None = None,
    ) -> None:
        from vision.adb_executor import validate_serial

        self.live_adb = bool(live_adb)
        self.serial = validate_serial(serial)
        self._screen_dims = screen_dims
        self.dispatched_commands: list[list[str]] = []
        self._shell: PersistentAdbShell | None = None
        self.last_dispatch_ms: float | None = None

    def tap_script(self, coords: list[tuple[int, int]]) -> str:
        """Device-side shell line that performs all taps of one action in order."""
        return f"; sleep {self.TAP_GAP_S:g}; ".join(f"input tap {x} {y}" for x, y in coords)

    def close(self) -> None:
        if self._shell is not None:
            self._shell.close()
            self._shell = None

    def _resolve_screen_dims(self) -> tuple[int, int]:
        if self._screen_dims is not None:
            return self._screen_dims
        if self.live_adb:
            import re

            adb_cmd = ["adb"] + (["-s", self.serial] if self.serial else []) + ["shell", "wm", "size"]
            try:
                r = subprocess.run(adb_cmd, capture_output=True, text=True, timeout=10, check=False)
                sizes = re.findall(r"(\d+)x(\d+)", r.stdout)
                if r.returncode == 0 and sizes:
                    w, h = map(int, sizes[-1])
                    if w > 0 and h > 0:
                        self._screen_dims = (w, h)
                        return self._screen_dims
            except (subprocess.TimeoutExpired, OSError):
                logger.warning("adb shell wm size failed; falling back to default screen dims", exc_info=True)
        self._screen_dims = self.DEFAULT_SCREEN_DIMS
        return self._screen_dims

    def compute_taps(self, action_msg: dict[str, Any]) -> list[tuple[int, int]]:
        from vision.adb_executor import taps

        slot = int(action_msg["action_card_slot"])
        row, col = int(action_msg["action_zone_xy"][0]), int(action_msg["action_zone_xy"][1])
        w, h = self._resolve_screen_dims()
        return list(taps(slot, row, col, w, h))

    async def dispatch(self, action_msg: dict[str, Any], active_source: str) -> list[str]:
        """Execute live taps only when ``live_adb=True`` and source is ``usb_phone``."""
        coords = self.compute_taps(action_msg)
        if not coords:
            return []

        w, h = self._resolve_screen_dims()
        validated_coords: list[tuple[int, int]] = []
        for x, y in coords:
            ix, iy = int(x), int(y)
            if not (0 <= ix <= w and 0 <= iy <= h):
                raise ValueError(f"tap coordinates out of screen bounds {(w, h)}: ({ix}, {iy})")
            validated_coords.append((ix, iy))

        adb_prefix = ["adb"] + (["-s", self.serial] if self.serial else [])
        commands = [adb_prefix + ["shell", "input", "tap", str(x), str(y)] for x, y in validated_coords]
        formatted = [" ".join(cmd) for cmd in commands]

        if self.live_adb and active_source == "usb_phone":
            script = self.tap_script(validated_coords)
            t0 = time.perf_counter()
            try:
                if self._shell is None:
                    self._shell = PersistentAdbShell(adb_prefix)
                self._shell.run(script)
            except (OSError, ValueError) as exc:
                logger.warning("persistent adb shell failed (%s); using one combined adb shell call", exc)
                try:
                    await asyncio.to_thread(
                        subprocess.run,
                        adb_prefix + ["shell", script],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5.0,
                    )
                except (subprocess.TimeoutExpired, OSError) as exc2:
                    logger.warning("ADB tap command failed (%s): %s", script, exc2)
            self.last_dispatch_ms = (time.perf_counter() - t0) * 1000
            self.dispatched_commands.extend(commands)
        return formatted


class _ClientSlot:
    """Single-slot non-blocking outbound mailbox for one WebSocket client."""

    def __init__(self, ws: Any, send_timeout_s: float) -> None:
        self.ws = ws
        self.send_timeout_s = float(send_timeout_s)
        self._latest: str | None = None
        self._wakeup = asyncio.Event()
        self._closed = False
        self.dropped_frames = 0
        self.sent_frames = 0

    def enqueue(self, payload: str) -> None:
        """Keep only the newest payload for this client; an unsent older one is dropped and counted."""
        if self._closed:
            return
        if self._latest is not None:
            self.dropped_frames += 1
        self._latest = payload
        self._wakeup.set()

    def stop(self) -> None:
        """Stop the drain loop and ignore further payloads."""
        self._closed = True
        self._wakeup.set()

    async def drain_loop(self) -> None:
        """Send the latest payload whenever one is waiting. A send error or timeout closes this client."""
        try:
            while not self._closed:
                await self._wakeup.wait()
                self._wakeup.clear()
                if self._closed:
                    break
                payload = self._latest
                self._latest = None
                if payload is None:
                    continue
                await asyncio.wait_for(self.ws.send(payload), timeout=self.send_timeout_s)
                self.sent_frames += 1
        except Exception:
            self._closed = True
            try:
                await self.ws.close()
            except Exception:
                logger.debug("ignored error", exc_info=True)


class BroadcastHub:
    """Non-blocking WebSocket fan-out hub; slow or dead clients never block callers."""

    def __init__(self, send_timeout_s: float = 0.25) -> None:
        self.send_timeout_s = float(send_timeout_s)
        self._clients: dict[Any, tuple[_ClientSlot, asyncio.Task[None]]] = {}

    @property
    def client_count(self) -> int:
        """Number of connected clients."""
        return len(self._clients)

    def register(self, ws: Any) -> _ClientSlot:
        """Add a client and start its drain task."""
        slot = _ClientSlot(ws, send_timeout_s=self.send_timeout_s)
        task = asyncio.create_task(slot.drain_loop())
        self._clients[ws] = (slot, task)
        task.add_done_callback(lambda _t, client_ws=ws: self._clients.pop(client_ws, None))
        return slot

    def unregister(self, ws: Any) -> None:
        """Remove a client and cancel its drain task."""
        entry = self._clients.pop(ws, None)
        if entry is None:
            return
        slot, task = entry
        slot.stop()
        if not task.done():
            task.cancel()

    def publish(self, payload: str) -> None:
        """Non-blocking latest-frame broadcast to all registered clients."""
        for slot, _task in list(self._clients.values()):
            slot.enqueue(payload)

    async def close_all(self) -> None:
        """Stop and close every client."""
        entries = list(self._clients.values())
        self._clients.clear()
        for slot, task in entries:
            slot.stop()
            task.cancel()
        if entries:
            await asyncio.gather(*(task for _slot, task in entries), return_exceptions=True)


class LiveOrchestrator:
    """2 Hz closed-loop serving orchestrator with runtime source failover."""

    def __init__(
        self,
        *,
        engine: PolicyEngine | None = None,
        source: str = "local_sim",
        host: str = "127.0.0.1",
        port: int = 8765,
        hz: float | None = None,
        frame_timeout_s: float = FRAME_TIMEOUT_S,
        live_adb: bool = False,
        adb_serial: str | None = None,
        record_video: Path | str | None = None,
        seed: int = 0,
        send_timeout_s: float = 0.25,
        source_factories: dict[str, Callable[[], StateSource]] | None = None,
    ) -> None:
        self.engine = engine if engine is not None else PolicyEngine()
        self.host = host
        self.port = int(port)
        self.hz = float(Validators.DECISION_HZ if hz is None else hz)
        if self.hz <= 0:
            raise ValueError("hz must be positive")
        self.frame_timeout_s = float(frame_timeout_s)
        self.seed = int(seed)
        self.adb_serial = adb_serial
        self.record_video = Path(record_video) if record_video else None
        self.dispatcher = AdbActionDispatcher(live_adb=live_adb, serial=adb_serial)
        self.hub = BroadcastHub(send_timeout_s=send_timeout_s)
        self.fallback = FrameFallback(timeout_s=self._fallback_timeout(canonicalize_source_name(source)))

        self._source_factories: dict[str, Callable[[], StateSource]] = {
            "mock": lambda: MockStateSource(seed=self.seed),
            "local_sim": lambda: LocalSimStateSource(seed=self.seed),
            "usb_phone": lambda: UsbPhoneStateSource(
                serial=self.adb_serial,
                capture_timeout_s=min(self.frame_timeout_s, PHONE_CAPTURE_WAIT_S),
                record_video=self.record_video,
            ),
        }
        if source_factories:
            for key, factory in source_factories.items():
                self._source_factories[canonicalize_source_name(key)] = factory

        self._source_lock = asyncio.Lock()
        self._active_source_name: str = canonicalize_source_name(source)
        self._source: StateSource = self._source_factories[self._active_source_name]()

        self.ticks = 0
        self.stale_frames = 0
        self.last_envelope: dict[str, Any] | None = None
        self.last_error: str | None = None

    def _fallback_timeout(self, source: str) -> float:
        """The phone needs time to decode + extract (~120-170 ms on a loaded CPU): give it most of the 2 Hz tick."""
        if source == "usb_phone":
            return max(self.frame_timeout_s, PHONE_FRAME_TIMEOUT_S)
        return self.frame_timeout_s

    @property
    def active_source_name(self) -> str:
        """Canonical name of the state source now in use."""
        return self._active_source_name

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "type": "status",
            "source": self._active_source_name,
            "available_sources": list(VALID_SOURCES),
            "hz": self.hz,
            "live_adb": self.dispatcher.live_adb,
            "ticks": self.ticks,
            "stale_frames": self.stale_frames,
            "clients": self.hub.client_count,
            "last_error": self.last_error,
            "last_dispatch_ms": self.dispatcher.last_dispatch_ms,
            "record_video": str(self.record_video) if self.record_video else None,
        }

    async def switch_source(self, target_source: str) -> dict[str, Any]:
        """Switch live state source cleanly at runtime without stopping the 2 Hz loop."""
        try:
            canonical = canonicalize_source_name(target_source)
        except ValueError as exc:
            self.last_error = str(exc)
            return {"type": "control_ack", "ok": False, "source": self._active_source_name, "error": str(exc)}

        async with self._source_lock:
            if canonical == self._active_source_name:
                return {"type": "control_ack", "ok": True, "source": self._active_source_name, "switched": False}
            try:
                new_source = await asyncio.to_thread(self._source_factories[canonical])
            except Exception as exc:
                msg = f"failed to activate {canonical}: {type(exc).__name__}: {exc}"
                self.last_error = msg
                return {"type": "control_ack", "ok": False, "source": self._active_source_name, "error": msg}

            old_source = self._source
            self._source = new_source
            self._active_source_name = canonical
            self.fallback = FrameFallback(timeout_s=self._fallback_timeout(canonical))
            self.engine.reset()
            self.last_error = None
            try:
                old_source.close()
            except Exception:
                logger.debug("ignored error", exc_info=True)
            return {"type": "control_ack", "ok": True, "source": self._active_source_name, "switched": True}

    async def step_once(self) -> dict[str, Any] | None:
        """Execute one decision tick: fetch/fallback -> infer -> dispatch -> broadcast."""
        async with self._source_lock:
            src = self._source
            src_name = self._active_source_name
            frame_result = await self.fallback.next_frame(src.next_state_message)

        if frame_result.stale:
            self.stale_frames += 1

        frame = frame_result.frame
        if frame is None:
            self.last_error = f"no valid frame yet ({frame_result.reason})"
            return None

        state_msg = Validators.encode_state_message(frame)
        policy_msg = self.engine.infer(state_msg)

        src.on_action(policy_msg)
        # Never tap on a stale (replayed) frame: the deterministic policy would repeat the last play on the same
        # picture, spending elixir twice. Fresh frames only reach the phone.
        if frame_result.stale and src_name == "usb_phone":
            tap_cmds = []
        else:
            tap_cmds = await self.dispatcher.dispatch(policy_msg, active_source=src_name)

        self.ticks += 1
        envelope = {
            "vision_to_policy": state_msg,
            "policy_to_executor_and_ui": policy_msg,
            "meta": {
                "source": src_name,
                "stale": bool(frame_result.stale),
                "fallback_reason": frame_result.reason,
                "live_adb": self.dispatcher.live_adb,
                "tick": self.ticks,
                "tap_commands": tap_cmds,
                "dispatch_ms": self.dispatcher.last_dispatch_ms if tap_cmds and self.dispatcher.live_adb else None,
            },
        }
        self.last_envelope = envelope
        self.hub.publish(json.dumps(envelope))
        return envelope

    async def _handle_control_message(self, raw: str | bytes) -> dict[str, Any] | None:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return {"type": "control_ack", "ok": False, "error": "invalid_json"}
        if not isinstance(payload, dict):
            return {"type": "control_ack", "ok": False, "error": "expected_json_object"}

        cmd = str(payload.get("type") or payload.get("cmd") or "").strip().lower()
        if cmd in {"set_source", "switch_source"} or ("source" in payload and not cmd):
            target = payload.get("source")
            if not isinstance(target, str):
                return {"type": "control_ack", "ok": False, "error": "missing source field"}
            return await self.switch_source(target)
        if cmd in {"get_status", "status"}:
            return self.status_snapshot()
        return {"type": "control_ack", "ok": False, "error": f"unknown command {cmd!r}"}

    async def _ws_handler(self, ws: Any) -> None:
        self.hub.register(ws)
        try:
            async for raw in ws:
                reply = await self._handle_control_message(raw)
                if reply is not None:
                    try:
                        await asyncio.wait_for(ws.send(json.dumps(reply)), timeout=self.hub.send_timeout_s)
                    except Exception:
                        logger.debug("control reply send failed", exc_info=True)
                        break
        except Exception:
            logger.debug("ignored error", exc_info=True)
        finally:
            self.hub.unregister(ws)

    async def run(
        self,
        *,
        max_ticks: int | None = None,
        stop_event: asyncio.Event | None = None,
        on_ready: Callable[[int], None] | None = None,
    ) -> None:
        """Start the WebSocket server and run the 2 Hz decision loop until stopped."""
        from websockets.asyncio.server import serve

        from serve.ws_security import WS_MAX_SIZE, allowed_origins

        period = 1.0 / self.hz
        try:
            async with serve(
                self._ws_handler,
                self.host,
                self.port,
                origins=allowed_origins(),
                max_size=WS_MAX_SIZE,
            ) as server:
                bound_port = self.port
                if server.sockets:
                    bound_port = int(server.sockets[0].getsockname()[1])
                if on_ready is not None:
                    on_ready(bound_port)
                print(
                    f"[orchestrator] ws://{self.host}:{bound_port} source={self._active_source_name} "
                    f"hz={self.hz} live_adb={self.dispatcher.live_adb}",
                    flush=True,
                )
                next_tick = time.monotonic()
                emitted = 0
                while True:
                    if stop_event is not None and stop_event.is_set():
                        break
                    if max_ticks is not None and emitted >= max_ticks:
                        break
                    await self.step_once()
                    emitted += 1
                    next_tick += period
                    delay = next_tick - time.monotonic()
                    if delay > 0:
                        if stop_event is not None:
                            try:
                                await asyncio.wait_for(stop_event.wait(), timeout=delay)
                                break
                            except asyncio.TimeoutError:
                                pass
                        else:
                            await asyncio.sleep(delay)
                    else:
                        next_tick = time.monotonic()
        finally:
            await self.close()

    async def close(self) -> None:
        await self.hub.close_all()
        self.dispatcher.close()
        try:
            self._source.close()
        except Exception:
            logger.debug("ignored error", exc_info=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live 2 Hz Clash AI serving orchestrator.")
    parser.add_argument(
        "--source",
        default="local_sim",
        choices=list(VALID_SOURCES) + ["sim", "phone"],
        help="initial state source (default: local_sim)",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="optional .pt policy checkpoint")
    parser.add_argument("--variant", default="final", help="model variant for ml.league_model.build_model")
    parser.add_argument("--frame-stack", type=int, default=DEFAULT_FRAME_STACK)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hz", type=float, default=Validators.DECISION_HZ)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--serial", default=None, help="optional ADB device serial")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="log ADB tap coordinates without sending real taps (default)",
    )
    parser.add_argument("--live-adb", action="store_true", help="enable live ADB taps when source=usb_phone (overrides --dry-run)")
    parser.add_argument("--record-video", type=Path, default=None, help="optional .mp4 path to record live USB phone frames")
    parser.add_argument("--max-ticks", type=int, default=None, help="optional tick limit for smoke runs")
    args = parser.parse_args(argv)

    from serve.preflight import missing_model, missing_tools

    problem = missing_model(args.checkpoint)
    if problem is None and args.source in ("usb_phone", "phone"):
        problem = missing_tools()
    if problem:
        print(f"[league_orchestrator] {problem}", file=sys.stderr)
        return 2

    engine = PolicyEngine(
        checkpoint=args.checkpoint,
        variant=args.variant,
        frame_stack=args.frame_stack,
        deterministic=True,
    )
    orchestrator = LiveOrchestrator(
        engine=engine,
        source=args.source,
        host=args.host,
        port=args.port,
        hz=args.hz,
        live_adb=bool(args.live_adb),
        adb_serial=args.serial,
        record_video=args.record_video,
        seed=args.seed,
    )
    try:
        asyncio.run(orchestrator.run(max_ticks=args.max_ticks))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
