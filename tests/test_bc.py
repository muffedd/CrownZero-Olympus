import math

import numpy as np
import pytest
import yaml

from ml.bc_data import BCDataset, DataFormatError, make_synthetic, split_matches, validate_npz
from ml.masks import WAIT_INDEX
import ml.train_bc as _train_bc_mod
ROOT = getattr(_train_bc_mod, "ROOT", None)
main = _train_bc_mod.main


def test_synthetic_valid_and_mostly_wait(tmp_path):
    files = make_synthetic(4, 50, seed=0, out_dir=tmp_path)
    ds = BCDataset(files)
    assert len(ds) == 200
    wait_frac = (ds.t["card_label"] == WAIT_INDEX).float().mean().item()
    assert 0.7 < wait_frac < 0.95


def test_split_by_match(tmp_path):
    files = make_synthetic(5, 10, seed=0, out_dir=tmp_path)
    tr, va = split_matches(files, 0.2, seed=0)
    assert len(va) == 1 and len(tr) == 4 and not set(tr) & set(va)


def test_validation_names_file_and_array(tmp_path):
    f = make_synthetic(1, 10, seed=0, out_dir=tmp_path)[0]
    arrays = dict(np.load(f))
    arrays["global_vec"] = arrays["global_vec"].astype(np.float64)
    bad = tmp_path / "bad.npz"
    np.savez(bad, **arrays)
    with pytest.raises(DataFormatError, match=r"bad\.npz.*'global_vec'.*dtype"):
        validate_npz(bad)


@pytest.mark.skipif(ROOT is None, reason="SpatialPolicyNet bc trainer replaced by league train_bc")
def test_bc_one_epoch_end_to_end(tmp_path):
    data_dir = tmp_path / "data"
    make_synthetic(4, 50, seed=0, out_dir=data_dir)
    cfg = yaml.safe_load((ROOT / "ml" / "configs" / "bc.yaml").read_text())
    cfg.update(data_dir=str(data_dir), synthetic=False, epochs=1, out_dir=str(tmp_path / "runs"), batch_size=32)
    cfg_path = tmp_path / "bc.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(cfg_path), "--max-minutes", "1"]) == 0

    run_dir = tmp_path / "runs" / "ablation0_bc_synth_seed0"
    for name in ["best.pt", "config.yaml", "metrics.csv"]:
        assert (run_dir / name).exists(), name
    rows = (run_dir / "metrics.csv").read_text().strip().splitlines()
    header, last = rows[0].split(","), rows[-1].split(",")
    for k, v in zip(header, last):
        if "loss" in k:
            assert math.isfinite(float(v)), k
    assert list(run_dir.glob("ablation0_bc_synth_seed0_*M.pt"))
    assert list(run_dir.glob("ablation0_bc_synth_seed0_*M.json"))


def _one_play_match(tmp_path, hand_id, zone):
    """1-frame match: slot 0 holds deck card hand_id and is played at zone; troop mask = rows 4..7."""
    f = make_synthetic(1, 1, seed=0, out_dir=tmp_path)[0]
    a = dict(np.load(f))
    a["global_vec"][0, 4:8] = [hand_id, 0, 1, 2]
    a["card_label"][:] = 1
    a["card_mask"][:] = True
    a["zone_label"][:] = zone
    a["zone_mask"][:] = False
    a["zone_mask"][0, 48:] = True  # tactical rows 4..7
    p = tmp_path / f"play_{hand_id}_{zone}.npz"
    np.savez(p, **a)
    return p


def test_spell_may_target_any_zone(tmp_path):
    from contracts.validators import SPELL_IDS

    spell = min(SPELL_IDS)
    arrays = validate_npz(_one_play_match(tmp_path, spell, zone=5))  # enemy side, troop-illegal
    zm = arrays["zone_mask"]
    assert zm.shape == (1, 5, 96)
    assert zm[0, 1].all()  # spell slot: every zone
    assert zm[0, 2].sum() == 48  # troop slots: troop mask only


def test_troop_outside_mask_rejected(tmp_path):
    from contracts.validators import SPELL_IDS

    troop = min(set(range(8)) - SPELL_IDS)
    with pytest.raises(DataFormatError, match=r"'zone_label'.*illegal"):
        validate_npz(_one_play_match(tmp_path, troop, zone=5))
