"""Tests for the turnkey screen-recording-to-dataset and training pipeline."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.train_bc import TrajectoryBCDataset  # noqa: E402
from scripts.prepare_recordings import (  # noqa: E402
    infer_actions_from_frames,
    prepare_recordings,
)


def _make_frame(
    elixir: float,
    hand_ids: list[int],
    *,
    ally_hp: tuple[float, float, float] = (1.0, 1.0, 1.0),
    enemy_hp: tuple[float, float, float] = (1.0, 1.0, 1.0),
    time_norm: float = 0.2,
    troop_cell: tuple[int, int, int] | None = None,
) -> dict:
    """Create a canonical synthetic state dict matching vision.state_extractor.Extractor."""
    costs = {0: 3, 1: 3, 2: 5, 3: 4, 4: 4, 5: 3, 6: 4, 7: 3}
    sp = np.zeros((14, 16, 12), dtype=np.float32)
    # Channel 13: valid troop placement mask on rows 8..15 (tactical rows 4..7)
    sp[13, 8:16, :] = 1.0
    if troop_cell is not None:
        ch, r, c = troop_cell
        sp[ch, r, c] = 1.0

    gv = np.zeros((20,), dtype=np.float32)
    gv[0] = elixir / 10.0
    gv[1] = time_norm
    for i, cid in enumerate(hand_ids):
        gv[4 + i] = float(cid)
        gv[8 + i] = costs[cid] / 10.0 if cid >= 0 else 0.0
    gv[12] = 0.0
    gv[13:16] = ally_hp
    gv[16:19] = enemy_hp
    gv[19] = 0.2

    card_mask = np.array([1, 0, 0, 0, 0], dtype=np.uint8)
    for i, cid in enumerate(hand_ids):
        if cid >= 0 and costs[cid] <= elixir + 1e-3:
            card_mask[1 + i] = 1
    tile_mask = sp[13].reshape(8, 2, 12).min(axis=1).astype(np.uint8)

    return {
        "spatial": sp,
        "glob": gv,
        "card_mask": card_mask,
        "tile_mask": tile_mask,
    }


def test_infer_actions_from_frames_troop_spell_and_wait() -> None:
    """Verify card slot detection, troop/spell zone inference, and wait slot 0."""
    # Frame 0 -> 1: wait (no hand swap, elixir regens)
    f0 = _make_frame(5.0, [0, 1, 2, 6])
    f1 = _make_frame(5.5, [0, 1, 2, 6])
    # Frame 1 -> 2: play Knight (id=0, cost=3) in hand slot 0 -> head-1 slot 1;
    # troop appears at spatial (row=10, col=3) => tactical (row=5, col=3)
    f2 = _make_frame(2.8, [4, 1, 2, 6], troop_cell=(0, 10, 3))
    # Frame 2 -> 3: wait
    f3 = _make_frame(6.0, [4, 1, 2, 6])
    # Frame 3 -> 4: play Fireball (id=6, cost=4, spell) in hand slot 3 -> head-1 slot 4;
    # enemy-side RGB diff at top-left arena (tactical row 1, col 2) must be allowed for spells
    rgb3 = np.zeros((160, 120, 3), dtype=np.uint8)
    rgb4 = np.zeros((160, 120, 3), dtype=np.uint8)
    # Using full-frame arena_box=(0, 0, 1, 1): tactical row 1 -> y in [20, 40), col 2 -> x in [20, 30)
    rgb4[20:40, 20:30, :] = 220
    f4 = _make_frame(2.2, [4, 1, 2, 7])
    # Frame 4 -> 5: play Archers (id=1, cost=3) in hand slot 1 -> head-1 slot 2 with flat diff => fallback [5, 5]
    f5_pre = _make_frame(5.0, [4, 1, 2, 7])
    f5_post = _make_frame(2.0, [4, 3, 2, 7])

    frames = [f0, f1, f2, f3, f4, f5_pre, f5_post]
    rgbs = [None, None, None, rgb3, rgb4, None, None]

    slots, zones = infer_actions_from_frames(frames, raw_rgb_frames=rgbs, arena_box=(0.0, 0.0, 1.0, 1.0))

    assert slots.shape == (7,)
    assert zones.shape == (7, 2)
    # Wait on frame 0
    assert int(slots[0]) == 0
    assert zones[0].tolist() == [0, 0]
    # Knight played from hand slot 0 -> head-1 slot 1 at tactical [5, 3]
    assert int(slots[1]) == 1
    assert zones[1].tolist() == [5, 3]
    # Wait on frame 2
    assert int(slots[2]) == 0
    # Fireball (spell) played from hand slot 3 -> head-1 slot 4 at enemy-side [1, 2]
    assert int(slots[3]) == 4
    assert zones[3].tolist() == [1, 2]
    # Archers played from hand slot 1 -> head-1 slot 2 with flat diff -> safe legal fallback [5, 5]
    assert int(slots[5]) == 2
    assert zones[5].tolist() == [5, 5]
    # Last frame is always wait
    assert int(slots[6]) == 0


def test_prepare_recordings_video_and_folder_loadable_by_bc(tmp_path: Path) -> None:
    """Verify prepare_recordings produces a valid .npz with episode separation loadable by TrajectoryBCDataset."""
    in_dir = tmp_path / "human_matches"
    in_dir.mkdir()

    # 1. Create a tiny synthetic .mp4 video (12 frames at 2 fps = 6 seconds)
    video_path = in_dir / "match_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 2.0, (64, 64))
    assert writer.isOpened(), "cv2.VideoWriter failed to open mp4v"
    for i in range(12):
        frame = np.full((64, 64, 3), i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    # Mock Extractor that yields 12 valid match frames with a win (ally HP > enemy HP)
    class MockExtractor:
        def __init__(self, detect_units: bool = True) -> None:
            self.idx = 0

        def __call__(self, rgb: np.ndarray):
            i = self.idx
            self.idx += 1
            if i == 4:
                return _make_frame(3.0, [4, 1, 2, 6], ally_hp=(1.0, 1.0, 1.0), enemy_hp=(0.0, 1.0, 1.0), troop_cell=(0, 12, 6))
            return _make_frame(6.0, [0, 1, 2, 6], ally_hp=(1.0, 1.0, 1.0), enemy_hp=(0.0, 1.0, 1.0))

    # 2. Create a recorded match folder with states.jsonl (10 frames, loss: enemy HP > ally HP)
    folder = in_dir / "recorded_match_01"
    folder.mkdir()
    lines = []
    for i in range(10):
        f = _make_frame(
            5.0 if i < 5 else 2.0,
            [0, 1, 2, 6] if i < 5 else [4, 1, 2, 6],
            ally_hp=(0.0, 0.5, 1.0),
            enemy_hp=(1.0, 1.0, 1.0),
            time_norm=0.1 + i * 0.02,
        )
        msg = {
            "schema_version": "1.1.0",
            "timestamp_ms": 1000 + i * 500,
            "source": "usb_phone",
            "spatial_grid_b64": base64.b64encode(f["spatial"].tobytes()).decode("ascii"),
            "global_vector": [float(v) for v in f["glob"]],
            "legal_card_mask": f["card_mask"].tolist(),
            "legal_tile_mask_b64": base64.b64encode(f["tile_mask"].tobytes()).decode("ascii"),
        }
        lines.append(json.dumps(msg))
    (folder / "states.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_npz = tmp_path / "processed" / "human_bc.npz"
    summary = prepare_recordings(
        input_dir=in_dir,
        out_path=out_npz,
        fps=2.0,
        min_frames=5,
        extractor_cls=MockExtractor,
    )

    assert summary["videos_processed"] == 1
    assert summary["folders_processed"] == 1
    assert summary["total_frames"] >= 20
    assert summary["play_frames"] >= 2
    assert out_npz.is_file()

    # Check exact .npz keys, shapes, dtypes, episode separation, and win_target
    with np.load(out_npz, allow_pickle=False) as npz:
        expected_keys = {
            "spatial_grid",
            "global_vector",
            "legal_card_mask",
            "legal_tile_mask",
            "action_card_slot",
            "action_zone_xy",
            "episode_id",
            "win_target",
        }
        assert expected_keys.issubset(set(npz.files))
        n = npz["spatial_grid"].shape[0]
        assert npz["spatial_grid"].shape == (n, 14, 16, 12)
        assert npz["spatial_grid"].dtype == np.float32
        assert npz["global_vector"].shape == (n, 20)
        assert npz["global_vector"].dtype == np.float32
        assert npz["legal_card_mask"].shape == (n, 5)
        assert npz["legal_card_mask"].dtype == np.uint8
        assert npz["legal_tile_mask"].shape == (n, 8, 12)
        assert npz["legal_tile_mask"].dtype == np.uint8
        assert npz["action_card_slot"].shape == (n,)
        assert npz["action_card_slot"].dtype == np.int64
        assert npz["action_zone_xy"].shape == (n, 2)
        assert npz["action_zone_xy"].dtype == np.int64
        assert npz["episode_id"].shape == (n,)
        assert npz["episode_id"].dtype == np.int64
        assert npz["win_target"].shape == (n,)
        assert npz["win_target"].dtype == np.float32

        # Two distinct episodes: episode 0 won (1.0), episode 1 lost (0.0)
        ep_ids = np.unique(npz["episode_id"])
        assert ep_ids.tolist() == [0, 1]
        assert np.allclose(npz["win_target"][npz["episode_id"] == 0], 1.0)
        assert np.allclose(npz["win_target"][npz["episode_id"] == 1], 0.0)

    # Must load cleanly in TrajectoryBCDataset
    ds = TrajectoryBCDataset(out_npz, frame_stack=4)
    assert len(ds) == summary["total_frames"]
    sample = ds[0]
    assert sample["spatial"].shape == (56, 16, 12)
    assert sample["global_vec"].shape == (20,)


def test_frontier_full_8h_yaml_valid() -> None:
    """Verify ml/configs/frontier_full_8h.yaml parses cleanly and matches train_ppo_league keys."""
    cfg_path = REPO_ROOT / "ml" / "configs" / "frontier_full_8h.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    required = {
        "run_name": "frontier_2026_full",
        "variant": "final",
        "frame_stack": 4,
        "num_envs": 16,
        "rollout_steps": 256,
        "total_steps": 2000000,
        "ppo_epochs": 4,
        "minibatch_size": 512,
        "lr": 0.0003,
        "gamma": 0.995,
        "dual_gamma": True,
        "gae_lambda": 0.95,
        "clip_eps": 0.2,
        "policy_loss_type": "spo",
        "use_reward_scaling": True,
        "repo_coef": 0.02,
        "aux_belief_coef": 0.15,
        "magnet_kl_coef": 0.05,
        "use_legal_masks": True,
        "use_domain_rand": True,
        "use_aux_heads": True,
        "use_league": True,
        "stage1_steps": 300000,
        "stage2_steps": 800000,
        "eval_every_updates": 10,
        "eval_episodes": 16,
    }
    for key, val in required.items():
        assert key in cfg, f"Missing key {key} in frontier_full_8h.yaml"
        assert cfg[key] == val, f"Expected {key}={val!r}, got {cfg[key]!r}"


def test_train_from_recordings_fast_end_to_end_empty_dir(tmp_path: Path) -> None:
    """Verify train_from_recordings.py --fast --no-freeze --skip-audit runs cleanly with empty recordings."""
    empty_rec = tmp_path / "empty_recordings"
    empty_rec.mkdir()
    out_dir = tmp_path / "run_out"
    processed_npz = tmp_path / "processed" / "human_bc.npz"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_from_recordings.py"),
        "--recordings-dir",
        str(empty_rec),
        "--processed-npz",
        str(processed_npz),
        "--config",
        str(REPO_ROOT / "ml" / "configs" / "frontier_full_8h.yaml"),
        "--out-dir",
        str(out_dir),
        "--fast",
        "--no-freeze",
        "--skip-audit",
        "--device",
        "cpu",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pipeline failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "ppo" / "final.pt").is_file() or (out_dir / "ppo" / "best.pt").is_file()
