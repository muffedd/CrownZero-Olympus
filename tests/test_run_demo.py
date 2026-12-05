import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(*args):
    return subprocess.run([sys.executable, "scripts/run_demo.py", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)


def test_check_passes_with_release_checkpoint():
    r = _run("--check")
    assert r.returncode == 0 and "ok" in r.stdout


def test_check_fails_clearly_without_checkpoint(tmp_path):
    r = _run("--check", "--checkpoint", str(tmp_path / "nope.pt"))
    assert r.returncode == 2 and "model file not found" in r.stderr and "Traceback" not in r.stderr
