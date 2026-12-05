"""The committed offline dashboard bundle must be self-consistent and not git-ignored."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "ui" / "dashboard" / "dist"


def _referenced_assets() -> list[str]:
    html = (DIST / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="\./(assets/[^"]+)"', html)
    assert refs, "index.html references no bundled assets"
    return refs


def test_dist_index_references_existing_assets() -> None:
    missing = [r for r in _referenced_assets() if not (DIST / r).is_file()]
    assert not missing, f"dist/index.html points at missing files: {missing}"


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_dist_assets_are_not_gitignored() -> None:
    paths = [str((DIST / r).relative_to(ROOT).as_posix()) for r in _referenced_assets()]
    # `git check-ignore` exits 1 when none of the paths are ignored.
    res = subprocess.run(["git", "check-ignore", *paths], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 1, f"git ignores dashboard bundle files: {res.stdout.strip()}"
