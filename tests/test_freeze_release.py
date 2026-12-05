"""scripts/freeze_release.py: snapshot layout, manifest hash, and the refusals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ml.league_model import build_model
from scripts.freeze_release import FreezeError, freeze_release, main, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def blank_checkpoint(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ckpt") / "blank.pt"
    torch.save(build_model().state_dict(), path)
    return path


def test_freeze_writes_snapshot_with_matching_hash(blank_checkpoint, tmp_path):
    manifest = freeze_release("t-test", blank_checkpoint, out_root=tmp_path)
    target = tmp_path / "t-test"
    assert (target / "model.pt").is_file() and (target / "manifest.json").is_file()
    assert (target / "state_schema.json").is_file()
    on_disk = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["checkpoint_sha256"] == sha256_file(target / "model.pt") == manifest["checkpoint_sha256"]
    assert 0 < on_disk["parameter_count"] < on_disk["parameter_cap"]


def test_freeze_refuses_overwrite_unless_forced(blank_checkpoint, tmp_path):
    freeze_release("t-test", blank_checkpoint, out_root=tmp_path)
    with pytest.raises(FreezeError, match="refusing to overwrite"):
        freeze_release("t-test", blank_checkpoint, out_root=tmp_path)
    freeze_release("t-test", blank_checkpoint, out_root=tmp_path, force=True)


@pytest.mark.parametrize("tag", ["", "../escape", "has space", "-leading"])
def test_freeze_rejects_bad_tags(blank_checkpoint, tmp_path, tag):
    with pytest.raises(FreezeError, match="invalid release tag"):
        freeze_release(tag, blank_checkpoint, out_root=tmp_path)


def test_freeze_rejects_missing_checkpoint(tmp_path):
    with pytest.raises(FreezeError, match="missing checkpoint"):
        freeze_release("t-test", tmp_path / "nope.pt", out_root=tmp_path)


def test_cli_returns_1_and_prints_error(tmp_path, capsys):
    code = main(["--tag", "t-test", "--checkpoint", str(tmp_path / "nope.pt"), "--out-root", str(tmp_path)])
    assert code == 1
    assert "ERROR" in capsys.readouterr().err


def test_shipped_releases_match_their_manifests():
    for tag in ("v4-frozen",):
        rel = REPO_ROOT / "stable_release" / tag
        manifest = json.loads((rel / "manifest.json").read_text(encoding="utf-8"))
        assert sha256_file(rel / "model.pt") == manifest["checkpoint_sha256"], tag
