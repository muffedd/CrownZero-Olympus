"""scripts/stress_test_10_matches.py: helpers, a short real run, and the report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from contracts.frame_validators import Validators
from scripts.stress_test_10_matches import (
    _infer_outcome,
    _tile_mask_from_spatial,
    main,
    percentile_nearest_rank,
    render_markdown,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE = REPO_ROOT / "stable_release" / "v4-frozen" / "model.pt"


def _gv(ally=(1.0, 1.0, 1.0), enemy=(1.0, 1.0, 1.0)):
    g = np.zeros(20, dtype=np.float32)
    g[13:16] = ally
    g[16:19] = enemy
    return g


def test_percentile_nearest_rank():
    assert percentile_nearest_rank([], 0.95) == 0.0
    assert percentile_nearest_rank([5.0], 0.95) == 5.0
    assert percentile_nearest_rank([4, 1, 3, 2], 0.5) == 2.0
    assert percentile_nearest_rank(list(range(1, 101)), 0.95) == 95.0


def test_outcome_from_info_then_towers():
    assert _infer_outcome({"outcome": "Win"}, _gv()) == "win"
    assert _infer_outcome({"win": 0.1}, _gv()) == "loss"
    assert _infer_outcome({"win": 0.5}, _gv()) == "draw"
    assert _infer_outcome({"winner": "enemy"}, _gv()) == "loss"
    assert _infer_outcome({}, _gv(enemy=(1.0, 1.0, 0.0))) == "win"
    assert _infer_outcome({}, _gv(ally=(1.0, 1.0, 0.0))) == "loss"
    assert _infer_outcome({}, _gv()) == "draw"


def test_tile_mask_needs_both_spatial_rows_open():
    spatial = np.zeros(Validators.SPATIAL_SHAPE, dtype=np.float32)
    ch = Validators.PLACEMENT_CHANNEL
    spatial[ch, 8, 3] = 1.0  # only the top row of tile (4, 3)
    spatial[ch, 10, 5] = spatial[ch, 11, 5] = 1.0  # both rows of tile (5, 5)
    mask = _tile_mask_from_spatial(spatial)
    assert mask.shape == (8, 12) and mask[4, 3] == 0 and mask[5, 5] == 1


@pytest.mark.parametrize("passed", [True, False])
def test_render_markdown_header(passed):
    summary = {
        "passed": passed, "matches_requested": 0, "checkpoint": "m.pt", "timestamp_utc": "t", "wins": 0, "draws": 0,
        "losses": 0, "win_rate": 0.0, "mean_return": 0.0, "exceptions": 0, "validator_checks": 4,
        "validator_failures": 0, "validator_pass_rate": 1.0, "legality_violations": 0, "latency_p50_ms": 1.0,
        "latency_p95_ms": 2.0, "p95_budget_ms": 15.0, "latency_max_ms": 3.0, "matches": [],
    }
    assert ("PASS" if passed else "FAIL") in render_markdown(summary).splitlines()[0]


def test_two_match_run_passes_and_writes_reports(tmp_path):
    json_out, md_out = tmp_path / "s.json", tmp_path / "s.md"
    code = main(["--checkpoint", str(RELEASE), "--matches", "2", "--max-steps", "40",
                 "--json-out", str(json_out), "--md-out", str(md_out)])
    assert code == 0
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["passed"] and summary["exceptions"] == 0 and summary["validator_failures"] == 0
    assert len(summary["matches"]) == 2 and md_out.read_text(encoding="utf-8").startswith("# Endurance")
