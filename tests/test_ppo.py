import json

import numpy as np
import pytest
import torch
import yaml

from contracts.validators import SPELL_IDS
pytest.importorskip("royalesim")
from ml.train_ppo import ROOT, FrameStack, legal_masks, train

TROOP = min(set(range(8)) - SPELL_IDS)
SPELL = min(SPELL_IDS)


def _obs(hand, elixir_ok=(1, 1, 1, 1), tiles=None):
    g = np.zeros((1, 20), np.float32)
    g[0, 4:8] = hand
    tile = np.zeros((1, 8, 12), np.uint8) if tiles is None else tiles
    return {"global_vector": g, "legal_tile_mask": tile,
            "legal_card_mask": np.array([[1, *elixir_ok]], np.uint8)}


def test_legal_masks_spells_any_zone_troops_need_a_tile():
    cards, zones = legal_masks(_obs([SPELL, TROOP, TROOP, -1], elixir_ok=(1, 1, 0, 0)))
    assert cards.tolist() == [[True, True, False, False, False]]  # troop without a legal tile is illegal
    assert zones[0, 1].all() and not zones[0, 2].any()

    tiles = np.zeros((1, 8, 12), np.uint8)
    tiles[0, 6, 3] = 1
    cards, zones = legal_masks(_obs([TROOP, TROOP, TROOP, TROOP], tiles=tiles))
    assert cards.all()
    assert zones[0, 1].sum() == 1 and zones[0, 1, 6 * 12 + 3]


def test_frame_stack_oldest_first_and_new_match_repeats():
    f = lambda v: np.full((2, 14, 16, 12), v, np.float32)  # noqa: E731
    s = FrameStack(f(0))
    for v in (1, 2, 3):
        s.push(f(v), np.array([False, False]))
    assert s.stacked()[0, ::14, 0, 0].tolist() == [0, 1, 2, 3]  # channel 0 of each frame, oldest first
    s.push(f(9), np.array([False, True]))
    assert s.stacked()[0, ::14, 0, 0].tolist() == [1, 2, 3, 9]
    assert s.stacked()[1, ::14, 0, 0].tolist() == [9, 9, 9, 9]


def test_ppo_tiny_run_exports_a_servable_policy(tmp_path):
    from ml.model import build_model, load_config
    from serve.policy_server import Policy
    from contracts.validators import mock_state_frame

    cfg = yaml.safe_load((ROOT / "ml" / "configs" / "ppo.yaml").read_text())
    cfg.update(opponents=["passive", "random"], rollout_steps=16, total_env_steps=64, minibatch_size=16,
               update_epochs=1, torch_threads=2, out_dir=str(tmp_path / "runs"))
    cfg["eval"].update(opponents=["passive"], n_envs=2, matches_per_env=1, baseline=False)
    res = train(cfg, export_dir=str(tmp_path / "ckpt"), export_tag="tiny")

    assert len(res["history"]) == 2 and all(np.isfinite(r["loss_v"]) for r in res["history"])
    assert res["eval"][0]["matches"] == 2
    meta = json.loads(res["export"]["json"].read_text())
    assert meta["weights"].startswith("PPO stage 1") and meta["evaluation"]["trained"][0]["opponent"] == "passive"
    msg = Policy(res["export"]["pt"]).act(mock_state_frame(0))
    assert 0 <= msg["action_card_slot"] <= 4
    net = build_model(load_config(), seed=0)
    net.load_state_dict(torch.load(res["state_dict"], map_location="cpu", weights_only=True))
    assert (res["run_dir"] / "last.pt").exists() and (res["run_dir"] / "metrics.csv").exists()

    from ml.train_ppo import evaluate_checkpoint

    ev = evaluate_checkpoint(cfg, res["state_dict"], sidecar=res["export"]["json"], seed=1)
    assert ev["troops_blanked"][0]["troops_blanked"] and ev["troops_blanked"][0]["matches"] == 2
    assert "evaluation_final" in json.loads(res["export"]["json"].read_text())
