"""Unit and CLI tests for data/augment.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import Validators
from data.augment import (
    augment_npz_dataset,
    compute_wait_play_class_weights,
    mirror_global_vector_lr,
    mirror_sample_lr,
    mirror_spatial_grid_lr,
    mirror_tile_mask_lr,
    mirror_zone_index_lr,
    mirror_zone_xy_lr,
    verify_flip_symmetry,
)
from serve.mock_publisher import MockStatePublisher


def test_verify_flip_symmetry_passes():
    assert verify_flip_symmetry() is True


def test_mirror_sample_lr_dict_and_involution():
    frame = MockStatePublisher.state_frame(index=12, seed=4)
    gvec = frame.global_vector.copy()
    gvec[13] = 0.90  # ally_left
    gvec[14] = 0.25  # ally_right
    gvec[15] = 0.95  # ally_king
    gvec[16] = 0.80  # enemy_left
    gvec[17] = 0.40  # enemy_right
    gvec[18] = 1.00  # enemy_king

    sample = {
        "spatial_grid": frame.spatial_grid.copy(),
        "global_vector": gvec,
        "legal_card_mask": frame.legal_card_mask.copy(),
        "legal_tile_mask": frame.legal_tile_mask.copy(),
        "action_card_slot": 1,
        "action_zone_xy": [6, 3],
        "action_zone_idx": 6 * 12 + 3,
    }
    mirrored = mirror_sample_lr(sample)
    assert mirrored["action_zone_xy"] == [6, 8]
    assert mirrored["action_zone_idx"] == 6 * 12 + 8
    assert np.isclose(mirrored["global_vector"][13], 0.25)
    assert np.isclose(mirrored["global_vector"][14], 0.90)
    assert np.isclose(mirrored["global_vector"][15], 0.95)
    assert np.isclose(mirrored["global_vector"][16], 0.40)
    assert np.isclose(mirrored["global_vector"][17], 0.80)
    assert np.isclose(mirrored["global_vector"][18], 1.00)
    assert np.array_equal(mirrored["spatial_grid"][:, :, 0], sample["spatial_grid"][:, :, 11])
    assert np.array_equal(mirrored["legal_tile_mask"][:, 0], sample["legal_tile_mask"][:, 11])

    restored = mirror_sample_lr(mirrored)
    assert np.array_equal(restored["spatial_grid"], sample["spatial_grid"])
    assert np.array_equal(restored["global_vector"], sample["global_vector"])
    assert np.array_equal(restored["legal_tile_mask"], sample["legal_tile_mask"])
    assert restored["action_zone_xy"] == [6, 3]
    assert restored["action_zone_idx"] == 6 * 12 + 3


def test_mirror_sample_lr_positional_and_stacked():
    rng = np.random.default_rng(1)
    stacked = rng.random((56, 16, 12), dtype=np.float32)
    gvec = np.zeros(20, dtype=np.float32)
    gvec[13], gvec[14] = 0.6, 0.2
    gvec[16], gvec[17] = 0.7, 0.3

    out = mirror_sample_lr(stacked, gvec, action_zone_xy=[4, 0], action_zone_idx=48)
    assert out["spatial_grid"].shape == (56, 16, 12)
    assert np.array_equal(out["spatial_grid"][:, :, 11], stacked[:, :, 0])
    assert out["action_zone_xy"] == [4, 11]
    assert out["action_zone_idx"] == 59
    assert np.isclose(out["global_vector"][13], 0.2)
    assert np.isclose(out["global_vector"][16], 0.3)


def test_mirror_bounds_validation():
    with pytest.raises(ValueError):
        mirror_zone_xy_lr([8, 0])
    with pytest.raises(ValueError):
        mirror_zone_xy_lr([0, 12])
    with pytest.raises(ValueError):
        mirror_zone_index_lr(96)
    with pytest.raises(ValueError):
        mirror_spatial_grid_lr(np.zeros((10, 16, 12), dtype=np.float32))
    with pytest.raises(ValueError):
        mirror_global_vector_lr(np.zeros(19, dtype=np.float32))
    with pytest.raises(ValueError):
        mirror_tile_mask_lr(np.zeros((8, 10), dtype=np.uint8))


def test_compute_wait_play_class_weights_balances_wait_dominance():
    # 80% wait (slot 0), 20% distributed across slots 1..4
    slots = np.array([0] * 80 + [1] * 5 + [2] * 5 + [3] * 5 + [4] * 5, dtype=np.int64)
    info = compute_wait_play_class_weights(slots)
    assert info["total_samples"] == 100
    assert info["wait_count"] == 80
    assert info["play_count"] == 20
    assert np.isclose(info["wait_fraction"], 0.8)
    assert np.isclose(info["play_fraction"], 0.2)
    # Wait class weight must be strictly lower than play slot weights.
    w = info["class_weights"]
    assert len(w) == 5
    assert w[0] < w[1]
    assert np.allclose(w[1:], w[1])
    assert info["wait_play_weights"]["wait"] < info["wait_play_weights"]["play"]


def test_compute_wait_play_class_weights_handles_missing_class():
    slots = np.array([0, 0, 0, 1, 2], dtype=np.int64)
    info = compute_wait_play_class_weights(slots)
    assert info["counts"] == [3, 1, 1, 0, 0]
    assert info["class_weights"][3] == 0.0
    assert info["class_weights"][4] == 0.0
    assert info["class_weights"][0] < info["class_weights"][1]


def test_augment_npz_dataset_and_cli(tmp_path: Path):
    n = 15
    frames = [MockStatePublisher.state_frame(index=i, seed=7) for i in range(n)]
    spatial = np.stack([f.spatial_grid for f in frames]).astype(np.float32)
    gvec = np.stack([f.global_vector for f in frames]).astype(np.float32)
    # Make left/right tower HPs distinct per sample.
    gvec[:, 13] = np.linspace(0.5, 1.0, n, dtype=np.float32)
    gvec[:, 14] = np.linspace(0.1, 0.4, n, dtype=np.float32)
    gvec[:, 16] = np.linspace(0.6, 0.9, n, dtype=np.float32)
    gvec[:, 17] = np.linspace(0.2, 0.5, n, dtype=np.float32)
    card_mask = np.stack([f.legal_card_mask for f in frames]).astype(np.uint8)
    tile_mask = np.stack([f.legal_tile_mask for f in frames]).astype(np.uint8)
    action_slots = np.array([0, 0, 1, 0, 2, 0, 0, 3, 0, 4, 0, 0, 1, 0, 0], dtype=np.int64)
    action_zones = np.array([[4 + (i % 4), i % 12] for i in range(n)], dtype=np.int64)
    action_zone_idx = action_zones[:, 0] * 12 + action_zones[:, 1]

    in_path = tmp_path / "train.npz"
    out_path = tmp_path / "train_aug.npz"
    weights_path = tmp_path / "weights.json"
    np.savez_compressed(
        in_path,
        spatial_grid=spatial,
        global_vector=gvec,
        legal_card_mask=card_mask,
        legal_tile_mask=tile_mask,
        action_card_slot=action_slots,
        action_zone_xy=action_zones,
        action_zone_idx=action_zone_idx,
    )

    summary = augment_npz_dataset(in_path, out_path, weights_out=weights_path, chunk_size=4)
    assert summary["input_samples"] == n
    assert summary["output_samples"] == 2 * n
    assert out_path.is_file()
    assert weights_path.is_file()

    with np.load(out_path) as aug:
        assert aug["spatial_grid"].shape == (2 * n, 14, 16, 12)
        assert aug["global_vector"].shape == (2 * n, 20)
        assert aug["action_zone_xy"].shape == (2 * n, 2)
        # First N rows match originals verbatim.
        assert np.array_equal(aug["spatial_grid"][:n], spatial)
        assert np.array_equal(aug["global_vector"][:n], gvec)
        # Second N rows are exact horizontal mirrors.
        assert np.array_equal(aug["spatial_grid"][n:], spatial[:, :, :, ::-1])
        assert np.allclose(aug["global_vector"][n:, 13], gvec[:, 14])
        assert np.allclose(aug["global_vector"][n:, 14], gvec[:, 13])
        assert np.allclose(aug["global_vector"][n:, 16], gvec[:, 17])
        assert np.allclose(aug["global_vector"][n:, 17], gvec[:, 16])
        assert np.array_equal(aug["action_zone_xy"][n:, 0], action_zones[:, 0])
        assert np.array_equal(aug["action_zone_xy"][n:, 1], 11 - action_zones[:, 1])
        assert np.array_equal(
            aug["action_zone_idx"][n:],
            action_zones[:, 0] * 12 + (11 - action_zones[:, 1]),
        )
        # Spot-check mirrored rows pass strict schema validators.
        Validators.validate_spatial_grid(aug["spatial_grid"][n])
        Validators.validate_global_vector(aug["global_vector"][n])
        Validators.validate_legal_card_mask(aug["legal_card_mask"][n])
        Validators.validate_legal_tile_mask(aug["legal_tile_mask"][n])

    weights_json = json.loads(weights_path.read_text(encoding="utf-8"))
    assert weights_json["total_samples"] == 2 * n
    assert weights_json["class_weights"][0] < weights_json["class_weights"][1]

    # Exercise CLI end-to-end.
    cli_out = tmp_path / "cli_aug.npz"
    cli_weights = tmp_path / "cli_weights.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "data.augment",
            "--verify-flip-symmetry",
            "--input",
            str(in_path),
            "--output",
            str(cli_out),
            "--weights-out",
            str(cli_weights),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "verify_flip_symmetry: PASS" in proc.stdout
    assert cli_out.is_file() and cli_weights.is_file()
