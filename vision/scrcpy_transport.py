"""Opt-in low-latency phone transport over scrcpy-server (v3.3+, unrooted Android 12-16, USB debugging only).

Why: `adb shell input` costs ~100-300 ms per tap and `screencap` ~200 ms per frame. scrcpy-server keeps one
H.264 video socket and one control socket open, so a card drag can be injected as raw touch events in ~38 ms and the
newest frame is always a few ms old. Nothing here runs unless you call it: importing this module opens no socket and
starts no process. The only I/O is local: `adb` over USB and a loopback port that `adb forward` opens to the phone.

  python -m vision.scrcpy_transport SERVER_JAR [--serial SERIAL] [--version 3.3.1]   connect, print size, grab one frame

  with ScrcpySession.start("scrcpy-server.jar") as s:      # needs adb on PATH; the jar ships with scrcpy releases
      s.control.fast_play_drag((x_card, y_card), (x_target, y_target))
      frame = s.video.latest()                              # HxWx3 uint8 RGB, or None until the first frame decodes

Wire format (scrcpy v3.x `ControlMessage`, all big-endian), INJECT_TOUCH_EVENT = 32 bytes:
  u8 type=2 | u8 action | i64 pointer_id | i32 x | i32 y | u16 screen_w | u16 screen_h | u16 pressure | u32 action_button | u32 buttons
"""
from __future__ import annotations

import argparse
import secrets
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence

TYPE_INJECT_TOUCH_EVENT = 2
ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2  # android MotionEvent.ACTION_*
POINTER_ID_GENERIC_FINGER = -2                 # scrcpy's SC_POINTER_ID_GENERIC_FINGER (u64 0xFFFF...FE on the wire)
PRESSURE_DOWN, PRESSURE_UP = 0xFFFF, 0         # u16 fixed point, 0xFFFF = 1.0
TOUCH_FORMAT = ">BBqiiHHHII"
TOUCH_SIZE = struct.calcsize(TOUCH_FORMAT)  # 32
assert TOUCH_SIZE == 32

SERVER_REMOTE_PATH = "/data/local/tmp/scrcpy-server.jar"
DEFAULT_SERVER_VERSION = "3.3.1"  # must equal the jar's version, the server refuses a mismatch
DEFAULT_DRAG_MS = 38.0
Point = Sequence[float]


def pack_touch(action: int, x: float, y: float, screen_w: int, screen_h: int, pointer_id: int = POINTER_ID_GENERIC_FINGER,
               pressure: Optional[int] = None, action_button: int = 0, buttons: int = 0) -> bytes:
    """One INJECT_TOUCH_EVENT message, exactly 32 bytes. (x, y) are clamped to the screen and rounded to whole pixels."""
    if action not in (ACTION_DOWN, ACTION_UP, ACTION_MOVE):
        raise ValueError(f"unknown touch action {action}")
    if not (0 < screen_w <= 0xFFFF and 0 < screen_h <= 0xFFFF):
        raise ValueError(f"screen size {screen_w}x{screen_h} does not fit the u16 fields")
    px = min(max(int(round(x)), 0), screen_w - 1)
    py = min(max(int(round(y)), 0), screen_h - 1)
    if pressure is None:
        pressure = PRESSURE_UP if action == ACTION_UP else PRESSURE_DOWN
    return struct.pack(TOUCH_FORMAT, TYPE_INJECT_TOUCH_EVENT, action, pointer_id, px, py, screen_w, screen_h, pressure, action_button, buttons)


def unpack_touch(data: bytes) -> dict:
    """Inverse of pack_touch (for tests and logs)."""
    t, action, pid, x, y, w, h, pressure, action_button, buttons = struct.unpack(TOUCH_FORMAT, data)
    return dict(type=t, action=action, pointer_id=pid, x=x, y=y, screen_w=w, screen_h=h, pressure=pressure,
                action_button=action_button, buttons=buttons)


class ScrcpyControlClient:
    """Touch injection over scrcpy's control socket. `sock` is anything with sendall(); the clock is injectable for tests."""

    def __init__(self, sock, screen_size: tuple[int, int], clock: Callable[[], float] = time.perf_counter,
                 sleep: Callable[[float], None] = time.sleep, pointer_id: int = POINTER_ID_GENERIC_FINGER):
        self.sock, self.size, self.clock, self._sleep, self.pointer_id = sock, (int(screen_size[0]), int(screen_size[1])), clock, sleep, pointer_id

    def touch(self, action: int, x: float, y: float) -> bytes:
        msg = pack_touch(action, x, y, self.size[0], self.size[1], self.pointer_id)
        self.sock.sendall(msg)
        return msg

    def _wait_until(self, t: float) -> None:
        """Sleep to within ~1.5 ms of t, then spin: time.sleep alone overshoots by up to 15 ms on Windows."""
        while (left := t - self.clock()) > 0:
            self._sleep(left - 0.001 if left > 0.0015 else 0)  # the last ~1.5 ms is a yielding spin

    def tap(self, x: float, y: float, hold_ms: float = 8.0) -> None:
        self.touch(ACTION_DOWN, x, y)
        self._wait_until(self.clock() + hold_ms / 1000)
        self.touch(ACTION_UP, x, y)

    def fast_play_drag(self, start: Point, end: Point, total_ms: float = DEFAULT_DRAG_MS, moves: int = 4) -> float:
        """Press the card at `start`, glide to `end` in `moves` MOVE events, release there: DOWN, MOVE x moves, UP, spread
        evenly over `total_ms` (default ~38 ms). Returns the measured duration in ms."""
        moves = max(1, int(moves))
        t0 = self.clock()
        self.touch(ACTION_DOWN, start[0], start[1])
        for i in range(1, moves + 1):
            self._wait_until(t0 + total_ms / 1000 * i / (moves + 1))
            f = i / moves
            self.touch(ACTION_MOVE, start[0] + (end[0] - start[0]) * f, start[1] + (end[1] - start[1]) * f)
        self._wait_until(t0 + total_ms / 1000)
        self.touch(ACTION_UP, end[0], end[1])
        return (self.clock() - t0) * 1000

    def fast_two_tap(self, card: Point, target: Point, hold_ms: float = 8.0, gap_ms: float = 12.0) -> float:
        """Tap-card-then-tap-arena play: tap `card`, wait `gap_ms`, tap `target`. Returns the measured duration in ms."""
        t0 = self.clock()
        self.tap(card[0], card[1], hold_ms)
        self._wait_until(self.clock() + gap_ms / 1000)
        self.tap(target[0], target[1], hold_ms)
        return (self.clock() - t0) * 1000


def have_av() -> bool:
    import importlib.util
    return importlib.util.find_spec("av") is not None


class _SocketReader:
    """File-like read(n) over a socket, which is what PyAV's custom-IO opener wants."""

    def __init__(self, sock):
        self.sock = sock

    def read(self, n: int = -1) -> bytes:
        try:
            return self.sock.recv(n if n and n > 0 else 65536)
        except OSError:
            return b""


class ScrcpyVideoReader:
    """Decodes scrcpy's raw H.264 stream with PyAV (`fflags=nobuffer`, `flags=low_delay`) on a background thread and keeps
    only the newest frame, so a slow consumer never lags behind. Needs the `av` package; without it start() raises."""

    AV_OPTIONS = {"fflags": "nobuffer", "flags": "low_delay"}

    def __init__(self, source, clock: Callable[[], float] = time.perf_counter):
        self.source = source if hasattr(source, "read") else _SocketReader(source)
        self._clock = clock
        self._cv = threading.Condition()
        self._frame = None
        self._seq = 0
        self._at = 0.0
        self._error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "ScrcpyVideoReader":
        if not have_av():
            raise RuntimeError("PyAV is not installed: pip install av  (ScrcpyVideoReader needs it to decode the H.264 stream)")
        self._thread = threading.Thread(target=self._run, name="scrcpy-video", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        container = None
        try:
            import av
            container = av.open(self.source, mode="r", format="h264", options=dict(self.AV_OPTIONS))
            stream = container.streams.video[0]
            try:
                stream.thread_type = "SLICE"  # decode without frame-level threading delay
            except Exception:  # noqa: BLE001 - option support varies by PyAV build
                pass
            for packet in container.demux(stream):
                if self._stop.is_set():
                    break
                for frame in packet.decode():
                    img = frame.to_ndarray(format="rgb24")
                    with self._cv:
                        self._frame, self._seq, self._at = img, self._seq + 1, self._clock()
                        self._cv.notify_all()
        except BaseException as exc:  # noqa: BLE001 - surfaced to the consumer by latest()/frames()
            self._error = exc
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:  # noqa: BLE001 - closing after stream error
                    pass
            with self._cv:
                self._cv.notify_all()

    def latest(self):
        """-> (the newest decoded RGB frame, or None before the first one). Raises the decoder's error if it died."""
        if self._error is not None:
            raise RuntimeError(f"scrcpy video decoder stopped: {self._error!r}") from self._error
        with self._cv:
            return self._frame

    def age_ms(self) -> Optional[float]:
        with self._cv:
            return None if self._frame is None else (self._clock() - self._at) * 1000

    def frames(self, timeout: float = 5.0) -> Iterator:
        """Yield each new frame as it arrives (skipping any the consumer was too slow for)."""
        seen = 0
        while not self._stop.is_set():
            with self._cv:
                if not self._cv.wait_for(lambda: self._seq != seen or self._error is not None or self._stop.is_set(), timeout):
                    raise TimeoutError(f"no scrcpy video frame for {timeout} s")
                if self._error is not None:
                    raise RuntimeError(f"scrcpy video decoder stopped: {self._error!r}") from self._error
                if self._stop.is_set():
                    return
                seen, frame = self._seq, self._frame
            yield frame

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()


@dataclass
class ScrcpySession:
    """A running scrcpy-server on one phone: .video (ScrcpyVideoReader), .control (ScrcpyControlClient), .size (w, h)."""
    control: ScrcpyControlClient
    video: ScrcpyVideoReader
    size: tuple[int, int]
    device_name: str
    _socks: tuple
    _proc: Optional[subprocess.Popen]
    _adb: Sequence[str]
    _port: int

    @staticmethod
    def server_command(version: str, scid: int, max_fps: int = 60, bit_rate: int = 8_000_000, max_size: int = 0,
                       extra: Sequence[str] = ()) -> str:
        """The `app_process` command line that starts the server on the phone (video + control, forward tunnel, no audio,
        no per-frame headers so the byte stream after the codec meta is plain Annex-B H.264)."""
        opts = [version, f"scid={scid:08x}", "log_level=warn", "audio=false", "control=true", "tunnel_forward=true", "video_codec=h264",
                f"max_size={max_size}", f"max_fps={max_fps}", f"video_bit_rate={bit_rate}", "send_frame_meta=false",
                "send_device_meta=true", "send_codec_meta=true", "send_dummy_byte=true", "stay_awake=false", *extra]
        return f"CLASSPATH={SERVER_REMOTE_PATH} app_process / com.genymobile.scrcpy.Server " + " ".join(opts)

    @classmethod
    def start(cls, server_jar: str | Path, serial: Optional[str] = None, version: str = DEFAULT_SERVER_VERSION, port: int = 27183,
              adb: str = "adb", connect_timeout: float = 10.0, **server_opts) -> "ScrcpySession":
        import re
        from vision.adb_executor import validate_serial

        jar = Path(server_jar)
        if not jar.is_file():
            raise FileNotFoundError(f"scrcpy-server jar not found: {jar} (download it from the scrcpy release matching --version)")
        serial = validate_serial(serial)
        if not isinstance(version, str) or not re.match(r"^[0-9A-Za-z._-]{1,32}$", version):
            raise ValueError(f"invalid scrcpy server version: {version!r}")
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            raise ValueError(f"invalid TCP port: {port!r}")
        base = [adb, *(["-s", serial] if serial else [])]
        scid = secrets.randbits(31)
        subprocess.run([*base, "push", str(jar), SERVER_REMOTE_PATH], check=True, capture_output=True, timeout=30)
        subprocess.run([*base, "forward", f"tcp:{port}", f"localabstract:scrcpy_{scid:08x}"], check=True, capture_output=True, timeout=10)
        proc = subprocess.Popen([*base, "shell", cls.server_command(version, scid, **server_opts)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        socks: list = []
        try:
            video = cls._connect(port, connect_timeout, proc)  # the server accepts video first, then control
            socks.append(video)
            video.settimeout(connect_timeout)
            name = cls._read_exact(video, 64).split(b"\0", 1)[0].decode("utf-8", "replace")
            codec, w, h = struct.unpack(">III", cls._read_exact(video, 12))
            video.settimeout(None)
            control = cls._connect(port, connect_timeout, proc, expect_dummy=False)
            socks.append(control)
            control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            reader = ScrcpyVideoReader(video).start()
            return cls(ScrcpyControlClient(control, (w, h)), reader, (w, h), name, tuple(socks), proc, base, port)
        except BaseException:
            for s in socks:
                try:
                    s.close()
                except OSError:
                    pass
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            try:
                subprocess.run([*base, "forward", "--remove", f"tcp:{port}"], capture_output=True, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
            raise

    @staticmethod
    def _read_exact(sock, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("scrcpy-server closed the connection during the handshake")
            buf += chunk
        return buf

    @classmethod
    def _connect(cls, port: int, timeout: float, proc, expect_dummy: bool = True):
        """Loopback connect to the adb-forwarded port. adb accepts before the server listens, so the first (video) socket
        is only live once the server's dummy byte arrives; retry until then."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read().decode("utf-8", "replace") if proc.stdout else ""
                raise RuntimeError(f"scrcpy-server exited ({proc.returncode}): {out.strip()[:400]}")
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.settimeout(1.0)
                s.connect(("127.0.0.1", port))
                if expect_dummy and s.recv(1) == b"":
                    raise ConnectionError("no dummy byte yet")
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return s
            except OSError:
                s.close()
                time.sleep(0.1)
        raise TimeoutError("could not reach scrcpy-server through adb forward (is the phone authorised and the jar version right?)")

    def close(self) -> None:
        self.video.close()
        for s in self._socks:
            try:
                s.close()
            except OSError:
                pass
        if self._proc is not None:
            self._proc.kill()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        try:
            subprocess.run([*self._adb, "forward", "--remove", f"tcp:{self._port}"], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def __enter__(self) -> "ScrcpySession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Connect to a phone through scrcpy-server and report the screen size and one frame.")
    ap.add_argument("server_jar")
    ap.add_argument("--serial")
    ap.add_argument("--version", default=DEFAULT_SERVER_VERSION)
    a = ap.parse_args(argv)
    with ScrcpySession.start(a.server_jar, a.serial, a.version) as s:
        print(f"connected to {s.device_name!r}, screen {s.size[0]}x{s.size[1]}")
        t0 = time.time()
        while s.video.latest() is None and time.time() - t0 < 5:
            time.sleep(0.02)
        f = s.video.latest()
        print("first frame:", "none within 5 s" if f is None else f"{f.shape[1]}x{f.shape[0]} after {time.time() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
