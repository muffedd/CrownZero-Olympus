"""One-command demo, no phone: simulator + league policy + dashboard.

    python scripts/run_demo.py                      # then open http://127.0.0.1:8080
    python scripts/run_demo.py --checkpoint stable_release/v4-frozen/model.pt
    python scripts/run_demo.py --no-browser --check # only check that the files are in place

Starts two local processes (the league orchestrator on ws://127.0.0.1:8765 with the simulator as
the state source, and the offline dashboard on http://127.0.0.1:8080) and stops both on Ctrl+C.
Nothing leaves this machine and no phone is needed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serve.preflight import missing_model  # noqa: E402

DEFAULT_CHECKPOINT = REPO_ROOT / "stable_release" / "v4-frozen" / "model.pt"
DASHBOARD_PORT = 8080


def _augment_path_with_adb(env: dict[str, str]) -> dict[str, str]:
    import shutil

    if shutil.which("adb", path=env.get("PATH")):
        return env
    local_app = env.get("LOCALAPPDATA")
    if local_app:
        candidates = sorted(Path(local_app).glob("Microsoft/WinGet/Packages/Google.PlatformTools*/platform-tools"))
        candidates.append(Path(local_app) / "Android" / "Sdk" / "platform-tools")
        for folder in candidates:
            if (folder / "adb.exe").is_file():
                env = {**env, "PATH": f"{folder}{os.pathsep}{env.get('PATH', '')}"}
                break
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--dashboard-port", type=int, default=DASHBOARD_PORT, help="default 8080")
    ap.add_argument("--source", choices=("local_sim", "usb_phone"), default="local_sim", help="initial state source")
    ap.add_argument("--live-adb", action="store_true", help="arm live ADB taps whenever Live USB Phone is selected")
    ap.add_argument("--serial", default=None, help="optional ADB device serial")
    ap.add_argument("--record-video", type=Path, default=None, help="optional .mp4 path to record live phone frames")
    ap.add_argument("--no-browser", action="store_true", help="do not open the dashboard in a browser")
    ap.add_argument("--check", action="store_true", help="check the files are in place, then exit")
    args = ap.parse_args(argv)

    problem = missing_model(args.checkpoint)
    if problem is None and not (REPO_ROOT / "ui" / "dashboard" / "dist" / "index.html").is_file():
        problem = "dashboard bundle missing: build it once with  cd ui/dashboard && npm install && npm run build"
    if problem:
        print(f"[run_demo] {problem}", file=sys.stderr)
        return 2
    if args.check:
        print("[run_demo] ok: checkpoint and dashboard bundle found")
        return 0

    py = sys.executable
    # The orchestrator only accepts browser pages from allowed origins (serve/ws_security.py).
    env = _augment_path_with_adb(
        {**os.environ, "DASHBOARD_ORIGINS": f"http://127.0.0.1:{args.dashboard_port},http://localhost:{args.dashboard_port}"}
    )
    orch_cmd = [
        py, "-m", "serve.league_orchestrator",
        "--source", args.source,
        "--checkpoint", str(args.checkpoint),
    ]
    if args.live_adb:
        orch_cmd.append("--live-adb")
    if args.serial:
        orch_cmd.extend(["--serial", args.serial])
    if args.record_video:
        orch_cmd.extend(["--record-video", str(args.record_video)])
    procs = [
        subprocess.Popen(orch_cmd, cwd=REPO_ROOT, env=env),
        subprocess.Popen([py, "-m", "ui.dashboard", "--port", str(args.dashboard_port)], cwd=REPO_ROOT),
    ]
    url = f"http://127.0.0.1:{args.dashboard_port}"
    print(f"[run_demo] dashboard: {url}   (Ctrl+C stops everything)", flush=True)
    if not args.no_browser:
        time.sleep(1.5)
        webbrowser.open(url)
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        print("[run_demo] a process exited, stopping the other", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0 if all(p.returncode in (0, -15, None) for p in procs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
