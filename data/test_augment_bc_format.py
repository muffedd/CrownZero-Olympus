"""Mirror augmentation on the trainer's docs/DATA_FORMAT.md arrays (spatial, global_vec, zone_label, zone_mask)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.augment import (
    augment_npz_dataset,
    mirror_flat_zone_mask_lr,
    mirror_sample_lr,
    mirror_tile_mask_lr,
)
from ml.bc_data import make_synthetic, validate_npz


def test_flat_zone_mask_matches_tile_mask_flip():
    rng = np.random.default_rng(0)
    grid = rng.random((3, 8, 12)) < 0.5
    flat = grid.reshape(3, 96)
    assert np.array_equal(mirror_flat_zone_mask_lr(flat), mirror_tile_mask_lr(grid).reshape(3, 96))
    assert np.array_equal(mirror_flat_zone_mask_lr(mirror_flat_zone_mask_lr(flat)), flat)
    assert np.array_equal(mirror_flat_zone_mask_lr(flat[0]), mirror_tile_mask_lr(grid[0]).reshape(96))


def test_mirror_sample_bc_keys_known_placement_and_involution():
    gvec = np.zeros(20, dtype=np.float32)
    gvec[13:19] = [0.9, 0.2, 1.0, 0.7, 0.1, 1.0]
    zone_mask = np.zeros(96, dtype=bool)
    zone_mask[5 * 12 + 2] = True  # only legal tile: row 5, col 2
    sample = {
        "spatial": np.random.default_rng(1).random((56, 16, 12)).astype(np.float32),
        "global_vec": gvec,
        "card_label": 3,
        "zone_label": 5 * 12 + 2,
        "zone_mask": zone_mask,
    }
    m = mirror_sample_lr(sample)
    assert m["zone_label"] == 5 * 12 + 9
    assert np.flatnonzero(m["zone_mask"]).tolist() == [5 * 12 + 9]
    assert m["zone_mask"][m["zone_label"]]
    assert np.allclose(m["global_vec"][13:19], [0.2, 0.9, 1.0, 0.1, 0.7, 1.0])
    assert np.array_equal(m["spatial"], sample["spatial"][..., ::-1])

    back = mirror_sample_lr(m)
    assert back["zone_label"] == sample["zone_label"]
    assert np.array_equal(back["zone_mask"], zone_mask)
    assert np.array_equal(back["global_vec"], gvec)
    assert np.array_equal(back["spatial"], sample["spatial"])

    wait = dict(sample, card_label=0, zone_label=0)
    assert mirror_sample_lr(wait)["zone_label"] == 0  # stored 0 on wait frames is kept


def test_augment_npz_dataset_mirrors_bc_format(tmp_path: Path):
    src = make_synthetic(1, 64, seed=3, out_dir=tmp_path / "in", wait_frac=0.5)[0]
    out = tmp_path / "aug.npz"
    summary = augment_npz_dataset(src, out, chunk_size=7)
    n = summary["input_samples"]
    assert summary["output_samples"] == 2 * n

    with np.load(src) as a, np.load(out) as b:
        orig, aug = dict(a), dict(b)

    for key in orig:
        assert np.array_equal(aug[key][:n], orig[key])
    assert np.array_equal(aug["spatial"][n:], orig["spatial"][..., ::-1])
    g, gm = orig["global_vec"], aug["global_vec"][n:]
    assert np.array_equal(gm[:, [13, 14, 16, 17]], g[:, [14, 13, 17, 16]])
    assert np.array_equal(np.delete(gm, [13, 14, 16, 17], 1), np.delete(g, [13, 14, 16, 17], 1))
    assert np.array_equal(aug["zone_mask"][n:].reshape(n, 8, 12), orig["zone_mask"].reshape(n, 8, 12)[..., ::-1])

    play = orig["card_label"] != 0
    assert play.any() and (~play).any()
    row, col = np.divmod(orig["zone_label"][play], 12)
    assert np.array_equal(aug["zone_label"][n:][play], row * 12 + (11 - col))
    assert np.array_equal(aug["zone_label"][n:][~play], orig["zone_label"][~play])
    for key in ("card_label", "card_mask", "win_label", "enemy_elixir"):
        assert np.array_equal(aug[key][n:], orig[key])

    validate_npz(out)  # mirrored labels stay legal under the mirrored masks


def test_weights_out_reads_card_label(tmp_path: Path):
    src = make_synthetic(1, 40, seed=4, out_dir=tmp_path / "in", wait_frac=0.5)[0]
    weights = tmp_path / "weights.json"
    augment_npz_dataset(src, tmp_path / "aug.npz", weights_out=weights)
    info = json.loads(weights.read_text(encoding="utf-8"))
    with np.load(src) as d:
        assert info["wait_count"] == 2 * int((d["card_label"] == 0).sum())
