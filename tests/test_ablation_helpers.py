"""Pure helpers in scripts/run_all_ablations.py."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.run_all_ablations import FAST_BUDGET, FULL_BUDGET, _infer_win, _read_ppo_metrics_csv, _write_wandb_csv


def _gv(ally=(1.0, 1.0, 1.0), enemy=(1.0, 1.0, 1.0)):
    g = np.zeros(20, dtype=np.float32)
    g[13:16] = ally
    g[16:19] = enemy
    return g


def test_infer_win_prefers_explicit_flag():
    assert _infer_win({"win": True}, _gv()) == 1.0
    assert _infer_win({"win": False}, _gv()) == 0.0
    assert _infer_win({"win": 5}, _gv()) == 1.0  # clipped to [0, 1]


def test_infer_win_from_towers():
    assert _infer_win({}, _gv(enemy=(0.0, 1.0, 1.0))) == 1.0  # we took a tower
    assert _infer_win({}, _gv(ally=(1.0, 1.0, 0.0))) == 0.0   # our king fell
    assert _infer_win({}, _gv()) == 0.5                        # level on towers and hp
    assert _infer_win({}, _gv(enemy=(0.5, 1.0, 1.0))) == 1.0   # more hp left than the enemy


def test_wandb_csv_round_trip(tmp_path):
    rows = [{"name": "run", "step": 64, "loss": 0.5, "reward": -1.25, "win_rate": 0.25, "mean_return": -2.0, "episodes": 8}]
    path = tmp_path / "sub" / "m.csv"
    _write_wandb_csv(path, rows)
    back = _read_ppo_metrics_csv(path, "run")
    assert back[0]["step"] == 64 and back[0]["win_rate"] == pytest.approx(0.25) and back[0]["episodes"] == 8


def test_read_metrics_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("step,loss\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no metric rows"):
        _read_ppo_metrics_csv(path, "run")


def test_fast_budget_is_smaller_than_full():
    assert FAST_BUDGET.baseline_episodes < FULL_BUDGET.baseline_episodes
    assert FAST_BUDGET.ppo_fast_overrides is not None and FULL_BUDGET.ppo_fast_overrides is None
