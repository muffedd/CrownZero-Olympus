"""Process isolation, auto-restart, and 150 ms state-frame fallback.

Supervisor
    Runs serve.policy_server and serve.orchestrator as isolated child processes
    (the orchestrator reads the phone or simulator and drives the ADB executor itself) (own process group / session, own log file). Any child that
    exits is restarted within RESTART_DEADLINE_S (2 s). Repeated crash loops back
    off, but the backoff is capped below the deadline.

        python -m serve.watchdogs                 # supervise default children
        python -m serve.watchdogs --mock-vision   # mock state publisher instead of the orchestrator
        python -m serve.watchdogs --config children.json

    ``children.json`` maps names to argv lists, e.g. {"policy_server": ["python", "-m", "serve.policy_server"]}.

FrameFallback
    Used by the policy server / orchestrator on every 2 Hz tick: wait at most
    150 ms for a new state frame; if none arrives in time, or the one that arrives
    fails validation, reuse the last valid frame (flagged ``stale``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, IO

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.validators import ContractError, StateFrame, validate_state_message  # noqa: E402

FRAME_TIMEOUT_S = 0.150
RESTART_DEADLINE_S = 2.0
POLL_INTERVAL_S = 0.1
MAX_BACKOFF_S = 1.5  # must stay < RESTART_DEADLINE_S - POLL_INTERVAL_S
STABLE_RUN_S = 10.0  # a child alive this long resets its crash backoff

PY = sys.executable
DEFAULT_CHILDREN: dict[str, list[str]] = {
    "policy_server": [PY, "-m", "serve.policy_server"],
    "orchestrator": [PY, "-m", "serve.orchestrator"],
}
# Serves states on ws://127.0.0.1:8765 like the orchestrator, so it replaces it.
MOCK_VISION_CMD = [PY, "-m", "contracts.validators", "--mock-publish"]


# ---------------------------------------------------------------------------
# 150 ms last-valid-frame fallback
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameResult:
    frame: StateFrame | None
    stale: bool
    reason: str  # "fresh" | "timeout" | "invalid: ..." | "source_error: ..."


class FrameFallback:
    """Bound every state read to ``timeout_s``; fall back to the last valid frame."""

    def __init__(self, timeout_s: float = FRAME_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.last_valid: StateFrame | None = None
        self.fallback_count = 0

    def offer(self, raw: Any) -> FrameResult:
        """Validate a raw message; keep it if valid, else return the last valid frame."""
        try:
            frame = validate_state_message(raw)
        except ContractError as e:
            return self._fallback(f"invalid: {e}")
        if self.last_valid is not None and frame.timestamp_ms < self.last_valid.timestamp_ms:
            return self._fallback("invalid: timestamp went backwards")
        self.last_valid = frame
        return FrameResult(frame, stale=False, reason="fresh")

    async def next_frame(self, recv: Callable[[], Awaitable[Any]]) -> FrameResult:
        """Await ``recv()`` for at most ``timeout_s`` and validate the result."""
        try:
            raw = await asyncio.wait_for(recv(), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            return self._fallback("timeout")
        except Exception as e:  # dropped socket, etc.
            return self._fallback(f"source_error: {type(e).__name__}: {e}")
        return self.offer(raw)

    def _fallback(self, reason: str) -> FrameResult:
        self.fallback_count += 1
        return FrameResult(self.last_valid, stale=True, reason=reason)


# ---------------------------------------------------------------------------
# Subprocess supervisor
# ---------------------------------------------------------------------------

@dataclass
class Child:
    name: str
    argv: list[str]
    proc: subprocess.Popen | None = None
    log: IO | None = None
    restarts: int = 0
    started_at: float = 0.0
    consecutive_crashes: int = 0
    restart_due: float | None = None
    history: list[tuple[float, int | None]] = field(default_factory=list)  # (time, exit code)


class Supervisor:
    def __init__(
        self,
        children: dict[str, list[str]],
        log_dir: Path | str = REPO_ROOT / "logs" / "watchdog",
        poll_interval_s: float = POLL_INTERVAL_S,
        env: dict[str, str] | None = None,
    ):
        self.children = {n: Child(n, list(a)) for n, a in children.items()}
        self.log_dir = Path(log_dir)
        self.poll_interval_s = poll_interval_s
        self.env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONUNBUFFERED": "1", **(env or {})}
        self._stop = threading.Event()
        self._lock = threading.Lock()

    # -- lifecycle ----------------------------------------------------------
    def _spawn(self, child: Child) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if child.log is None or child.log.closed:
            child.log = open(self.log_dir / f"{child.name}.log", "ab", buffering=0)
        child.log.write(f"\n=== [{time.strftime('%H:%M:%S')}] start #{child.restarts} {child.argv}\n".encode())
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            child.proc = subprocess.Popen(
                child.argv, cwd=REPO_ROOT, env=self.env, stdin=subprocess.DEVNULL,
                stdout=child.log, stderr=subprocess.STDOUT, **kwargs,
            )
        except OSError as e:  # bad argv: treat as an immediate crash so backoff applies
            child.log.write(f"=== spawn failed: {e}\n".encode())
            child.proc = None
        child.started_at = time.monotonic()
        child.restart_due = None

    def start(self) -> None:
        with self._lock:
            for child in self.children.values():
                if child.proc is not None and child.proc.poll() is None:
                    continue  # already running: a second start() must not orphan it
                self._spawn(child)

    def check_once(self) -> list[str]:
        """Poll all children once; schedule/perform restarts. Returns names restarted."""
        restarted = []
        now = time.monotonic()
        with self._lock:
            for child in self.children.values():
                alive = child.proc is not None and child.proc.poll() is None
                if alive:
                    if now - child.started_at >= STABLE_RUN_S:
                        child.consecutive_crashes = 0
                    continue
                if child.restart_due is None:
                    code = child.proc.returncode if child.proc else None
                    child.history.append((now, code))
                    child.consecutive_crashes += 1
                    delay = min(MAX_BACKOFF_S, 0.1 * 2 ** (child.consecutive_crashes - 1))
                    child.restart_due = now + delay
                    print(f"[watchdog] {child.name} exited (code={code}); restarting in {delay:.2f}s", flush=True)
                if now >= child.restart_due:
                    child.restarts += 1
                    self._spawn(child)
                    restarted.append(child.name)
        return restarted

    def _check_default_policy_model(self) -> None:
        """Say plainly that the default policy model is missing instead of restarting a crashing child."""
        ps = self.children.get("policy_server")
        if ps is None or ps.argv != DEFAULT_CHILDREN["policy_server"]:
            return
        model = Path(os.environ.get("POLICY_MODEL", REPO_ROOT / "stable_release/policy.pt"))
        if not model.is_file():
            sys.exit(
                f"[watchdogs] policy model not found: {model}\n"
                "Export a blank-weight model first (README, Quick start), or set POLICY_MODEL to a TorchScript .pt."
            )

    def run(self) -> None:
        self._check_default_policy_model()
        self.start()
        while not self._stop.is_set():
            self.check_once()
            self._stop.wait(self.poll_interval_s)
        self.shutdown()

    def stop(self) -> None:
        self._stop.set()

    def shutdown(self, grace_s: float = 3.0) -> None:
        with self._lock:
            for child in self.children.values():
                p = child.proc
                if p is None or p.poll() is not None:
                    continue
                try:
                    if os.name == "nt":
                        p.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(p.pid, signal.SIGTERM)
                except (OSError, ValueError):
                    pass
            deadline = time.monotonic() + grace_s
            for child in self.children.values():
                p = child.proc
                if p is not None:
                    try:
                        p.wait(timeout=max(0.0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        if os.name == "nt":
                            try:
                                subprocess.run(
                                    ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                                    capture_output=True,
                                    timeout=10,
                                )
                            except (subprocess.TimeoutExpired, OSError):
                                pass
                        else:
                            try:
                                os.killpg(p.pid, signal.SIGKILL)
                            except OSError:
                                pass
                        try:
                            p.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                if child.log and not child.log.closed:
                    child.log.close()

    def status(self) -> dict[str, dict]:
        with self._lock:
            return {
                c.name: {
                    "pid": c.proc.pid if c.proc else None,
                    "alive": c.proc is not None and c.proc.poll() is None,
                    "restarts": c.restarts,
                }
                for c in self.children.values()
            }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="JSON file mapping child name -> argv list")
    p.add_argument("--mock-vision", action="store_true", help="replace the orchestrator with the mock state publisher")
    p.add_argument("--only", nargs="+", help="supervise only these children")
    p.add_argument("--log-dir", type=Path, default=REPO_ROOT / "logs" / "watchdog")
    args = p.parse_args(argv)

    children = dict(DEFAULT_CHILDREN)
    if args.config:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or not all(
            isinstance(k, str) and isinstance(v, list) and v and all(isinstance(arg, str) for arg in v)
            for k, v in cfg.items()
        ):
            raise SystemExit("config must be a JSON object mapping child names to non-empty lists of strings")
        children.update(cfg)
    if args.mock_vision:
        children.pop("orchestrator", None)
        children["mock_vision"] = MOCK_VISION_CMD
    if args.only:
        children = {k: v for k, v in children.items() if k in args.only}

    sup = Supervisor(children, log_dir=args.log_dir)

    # SIGTERM (and SIGBREAK / Ctrl+Break on Windows) end the run loop cleanly;
    # the finally block guarantees children are reaped and never orphaned.
    def _on_signal(signum, frame):
        sup.stop()

    stop_signals = [signal.SIGTERM] + ([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])
    previous = {s: signal.signal(s, _on_signal) for s in stop_signals}
    try:
        sup.run()
    except KeyboardInterrupt:
        sup.stop()
    finally:
        sup.shutdown()
        for s, h in previous.items():
            signal.signal(s, h)


if __name__ == "__main__":
    main()
