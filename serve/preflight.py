"""Friendly start-up checks. Each returns a problem message, or None when all is well."""

from __future__ import annotations

import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE_HINT = (
    "Use a release checkpoint: stable_release/v4-frozen/model.pt "
    "(untrained frontier-model initial weights (runs/v2_frontier_init.pt), 1,742,593 params, origin not yet confirmed, not a trained policy)."
)


def missing_model(path: Path | str | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if p.is_file():
        return None
    return f"model file not found: {p}\n{RELEASE_HINT}"


def missing_tools(names: tuple[str, ...] = ("adb", "ffmpeg")) -> str | None:
    missing = [n for n in names if shutil.which(n) is None]
    if not missing:
        return None
    return (
        f"{' and '.join(missing)} not found on PATH. The phone source needs both adb and ffmpeg. "
        "The simulator source (--source local_sim) needs neither."
    )
