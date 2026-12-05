"""Run the four live processes apart from each other.

state_extractor, policy_server, adb_executor, and dashboard each get their own
process group and log file. A child that exits is started again within 2 seconds.
FrameFallback waits 150 ms for a new state frame, then returns the last valid one.

    python -m serve.league_watchdogs
    python -m serve.league_watchdogs --mock-vision
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, IO

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import ContractError, StateFrame, Validators  # noqa: E402

FRAME_TIMEOUT_S = 0.150
RESTART_DEADLINE_S = 2.0
POLL_INTERVAL_S = 0.1
# Time to notice a dead child, plus this delay, stays inside the 2 s deadline.
MAX_BACKOFF_S = RESTART_DEADLINE_S - POLL_INTERVAL_S
STABLE_RUN_S = 10.0

PY = sys.executable
DEFAULT_CHILDREN: dict[str, list[str]] = {
    "state_extractor": [PY, "-m", "vision.state_extractor"],
    "policy_server": [PY, "-m", "serve.league_policy_server"],
    "adb_executor": [PY, "-m", "vision.adb_executor"],
    "dashboard": [PY, "-m", "ui.dashboard"],
}
MOCK_VISION_CMD = [PY, "-m", "serve.mock_publisher"]


@dataclass(frozen=True)
class FrameResult:
    """Outcome of one bounded frame read: the frame to use, whether it is a stale reuse, and why."""
    frame: StateFrame | None
    stale: bool
    reason: str


class FrameFallback:
    """Wait at most timeout_s. On a miss or a bad frame, keep the last valid one."""

    def __init__(self, timeout_s: float = FRAME_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.last_valid: StateFrame | None = None

    def offer(self, raw: Any) -> FrameResult:
        """Validate ``raw``; keep it if valid, otherwise fall back to the last valid frame."""
        try:
            frame = Validators.validate_state_message(raw)
        except ContractError as e:
            return self._fallback(f"invalid: {e}")
        if self.last_valid is not None and frame.timestamp_ms < self.last_valid.timestamp_ms:
            return self._fallback("invalid: timestamp went backwards")
        self.last_valid = frame
        return FrameResult(frame, stale=False, reason="fresh")

    async def next_frame(self, recv: Callable[[], Awaitable[Any]]) -> FrameResult:
        """Wait at most ``timeout_s`` for ``recv()``, then validate. A timeout or error falls back to the last valid frame."""
        try:
            raw = await asyncio.wait_for(recv(), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            return self._fallback("timeout")
        except Exception as e:
            return self._fallback(f"source_error: {type(e).__name__}: {e}")
        return self.offer(raw)

    def _fallback(self, reason: str) -> FrameResult:
        return FrameResult(self.last_valid, stale=True, reason=reason)


@dataclass
class Child:
    """One supervised process and its restart bookkeeping."""
    name: str
    argv: list[str]
    proc: subprocess.Popen | None = None
    log: IO[bytes] | None = None
    restarts: int = 0
    started_at: float = 0.0
    started: bool = False
    consecutive_crashes: int = 0
    restart_due: float | None = None


class Supervisor:
    """Runs the serving processes, restarts any that exit, and stops them all on shutdown."""
    def __init__(
        self,
        children: dict[str, list[str]],
        log_dir: Path | str = REPO_ROOT / "logs" / "watchdog",
        poll_interval_s: float = POLL_INTERVAL_S,
    ):
        self.children = {name: Child(name, list(argv)) for name, argv in children.items()}
        self.log_dir = Path(log_dir)
        self.poll_interval_s = poll_interval_s
        self.env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONUNBUFFERED": "1"}
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._stopping = False

    def start(self) -> None:
        """Start children that are not already running.

        A second call keeps the live process. It does not spawn a replacement
        and drop the first pid.
        """
        with self._lock:
            if self._stopping:
                return
            for child in self.children.values():
                if self._alive(child):
                    continue
                self._spawn(child)

    def install_signal_handlers(self) -> None:
        """SIGTERM and SIGINT stop every child, then exit."""

        def _handle(signum, _frame):
            self._stopping = True
            self._stop.set()
            try:
                self.shutdown()
            finally:
                os._exit(128 + int(signum))

        signal.signal(signal.SIGTERM, _handle)
        signal.signal(signal.SIGINT, _handle)

    def check_once(self) -> list[str]:
        """Poll every child once. Returns the names that were started again."""
        if self._stopping:
            return []
        restarted: list[str] = []
        now = time.monotonic()
        with self._lock:
            if self._stopping:
                return []
            for child in self.children.values():
                if not child.started:
                    continue
                if self._alive(child):
                    if now - child.started_at >= STABLE_RUN_S:
                        child.consecutive_crashes = 0
                    continue
                if child.restart_due is None:
                    code = child.proc.returncode if child.proc is not None else None
                    child.consecutive_crashes += 1
                    delay = min(MAX_BACKOFF_S, 0.1 * 2 ** (child.consecutive_crashes - 1))
                    child.restart_due = now + delay
                    print(
                        f"[watchdog] {child.name} exited (code={code}); restarting in {delay:.2f}s",
                        flush=True,
                    )
                if now >= child.restart_due:
                    child.restarts += 1
                    self._spawn(child)
                    restarted.append(child.name)
        return restarted

    def run(self) -> None:
        self.install_signal_handlers()
        self.start()
        try:
            while not self._stop.is_set() and not self._stopping:
                self.check_once()
                self._stop.wait(self.poll_interval_s)
        finally:
            self.shutdown()

    def shutdown(self, grace_s: float = 3.0) -> None:
        """Send SIGTERM to every child, wait up to ``grace_s`` seconds, kill the rest and close their logs."""
        self._stopping = True
        self._stop.set()
        with self._lock:
            for child in self.children.values():
                self._signal(child, signal.SIGTERM)
            deadline = time.monotonic() + grace_s
            for child in self.children.values():
                self._reap(child, deadline)
            for child in self.children.values():
                if child.log is not None and not child.log.closed:
                    child.log.close()

    def status(self) -> dict[str, dict]:
        with self._lock:
            return {
                child.name: {
                    "pid": child.proc.pid if child.proc is not None else None,
                    "alive": self._alive(child),
                    "restarts": child.restarts,
                }
                for child in self.children.values()
            }

    def _alive(self, child: Child) -> bool:
        return child.proc is not None and child.proc.poll() is None

    def _spawn(self, child: Child) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if child.log is None or child.log.closed:
            child.log = open(self.log_dir / f"{child.name}.log", "ab", buffering=0)
        child.log.write(f"\n=== start #{child.restarts} {child.argv}\n".encode())
        popen_kwargs: dict[str, Any] = {
            "cwd": REPO_ROOT,
            "env": self.env,
            "stdin": subprocess.DEVNULL,
            "stdout": child.log,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
        try:
            child.proc = subprocess.Popen(child.argv, **popen_kwargs)
        except OSError as e:
            child.log.write(f"=== spawn failed: {e}\n".encode())
            child.proc = None
        child.started = True
        child.started_at = time.monotonic()
        child.restart_due = None

    def _signal(self, child: Child, sig: int) -> None:
        proc = child.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                proc.terminate()
            else:
                os.killpg(proc.pid, sig)
        except OSError:
            pass

    def _reap(self, child: Child, deadline: float) -> None:
        proc = child.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Supervise extractor, policy, adb executor, and dashboard.")
    parser.add_argument("--mock-vision", action="store_true", help="run the mock publisher in place of state_extractor")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "logs" / "watchdog")
    args = parser.parse_args(argv)
    children = {name: list(cmd) for name, cmd in DEFAULT_CHILDREN.items()}
    if args.mock_vision:
        children["state_extractor"] = list(MOCK_VISION_CMD)
    Supervisor(children, log_dir=args.log_dir).run()


if __name__ == "__main__":
    main()
