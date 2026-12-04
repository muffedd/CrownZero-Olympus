"""Start-up checks give a plain message instead of a traceback."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from serve import preflight

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_missing_model_names_the_path_and_a_real_checkpoint(tmp_path):
    msg = preflight.missing_model(tmp_path / "nope.pt")
    assert msg and "nope.pt" in msg and "stable_release/v4-frozen/model.pt" in msg
    assert preflight.missing_model(None) is None
    assert preflight.missing_model(REPO_ROOT / "stable_release" / "v4-frozen" / "model.pt") is None


def test_missing_tools_lists_what_is_absent(monkeypatch):
    monkeypatch.setattr(preflight.shutil, "which", lambda name: None)
    msg = preflight.missing_tools()
    assert msg and "adb" in msg and "ffmpeg" in msg
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/" + name)
    assert preflight.missing_tools() is None


def test_league_orchestrator_exits_cleanly_on_missing_model(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "serve.league_orchestrator", "--checkpoint", str(tmp_path / "nope.pt")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 2
    assert "model file not found" in r.stderr and "Traceback" not in r.stderr


def test_watchdogs_exit_cleanly_on_missing_default_model(tmp_path):
    env_model = tmp_path / "nope.pt"
    import os

    r = subprocess.run(
        [sys.executable, "-m", "serve.watchdogs"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, env={**os.environ, "POLICY_MODEL": str(env_model)},
    )
    assert r.returncode != 0
    assert "policy model not found" in r.stderr and "Traceback" not in r.stderr
