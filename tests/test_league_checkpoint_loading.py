"""League policy server: checkpoints load as plain weights and match their manifest."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from serve.league_policy_server import PolicyEngine, _load_checkpoint_into_model

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE = REPO_ROOT / "stable_release" / "v4-frozen"


class _Pickled(nn.Module):
    """A module defined in this file: only a full pickle can restore it."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)


def test_release_checkpoint_loads_and_matches_manifest():
    engine = PolicyEngine(checkpoint=RELEASE / "model.pt")
    assert engine.parameter_count == json.loads((RELEASE / "manifest.json").read_text())["parameter_count"]


def test_tampered_checkpoint_is_refused(tmp_path: Path):
    for name in ("model.pt", "manifest.json"):
        shutil.copy(RELEASE / name, tmp_path / name)
    data = bytearray((tmp_path / "model.pt").read_bytes())
    data[-1] ^= 0xFF
    (tmp_path / "model.pt").write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="does not match manifest.json"):
        _load_checkpoint_into_model(nn.Linear(2, 2), tmp_path / "model.pt")


def test_full_pickle_checkpoint_is_not_loaded(tmp_path: Path):
    path = tmp_path / "pickled.pt"
    torch.save(_Pickled(), path)
    with pytest.raises(RuntimeError, match="weights_only=True"):
        _load_checkpoint_into_model(_Pickled(), path)


def test_plain_state_dict_without_manifest_loads(tmp_path: Path):
    src = nn.Linear(2, 2)
    path = tmp_path / "weights.pt"
    torch.save(src.state_dict(), path)
    dst = nn.Linear(2, 2)
    _load_checkpoint_into_model(dst, path)
    assert torch.equal(dst.weight, src.weight)


def test_missing_checkpoint_message_names_a_real_one(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="stable_release/v4-frozen/model.pt"):
        _load_checkpoint_into_model(nn.Linear(2, 2), tmp_path / "nope.pt")
