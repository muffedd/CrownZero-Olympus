"""Turnkey screen-recording and recorded-match-folder to BC dataset converter.

Converts raw Clash Royale screen recordings (.mp4, .mkv, .mov, .avi) and/or
recorded match folders (containing states.jsonl + optional taps.jsonl) into a
single compressed .npz dataset compatible with ml/train_bc.py and ml/finetune_live.py.

Usage:
    python scripts/prepare_recordings.py \
        --input-dir data/dataset_store/human_matches \
        --out data/dataset_store/processed/human_bc.npz \
        [--fps 2.0] [--min-frames 10] [--allow-empty]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.validators import (  # noqa: E402
    CARD_COSTS,
    G_ELIXIR,
    G_HAND_COSTS,
    G_HAND_IDS,
    SPELL_IDS,
    TILE_MASK_SHAPE,
)

VIDEO_EXTS = frozenset({".mp4", ".mkv", ".mov", ".avi"})
DEFAULT_ARENA_BOX = (0.04, 0.14, 0.96, 0.78)
CALIBRATION_PATH = REPO_ROOT / "vision" / "calibration.json"
SAFE_FALLBACK_ZONE = (5, 5)


def load_arena_box(path: Path = CALIBRATION_PATH) -> tuple[float, float, float, float]:
    """Load normalized [x0, y0, x1, y1] arena bounding box from calibration.json."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        x0, y0, x1, y1 = data["arena"]
        return float(x0), float(y0), float(x1), float(y1)
    except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError):
        return DEFAULT_ARENA_BOX


def _get_spatial(frame: dict[str, Any]) -> np.ndarray:
    arr = frame["spatial"] if "spatial" in frame else frame["spatial_grid"]
    return np.asarray(arr, dtype=np.float32)


def _get_global(frame: dict[str, Any]) -> np.ndarray:
    arr = frame["glob"] if "glob" in frame else frame["global_vector"]
    return np.asarray(arr, dtype=np.float32)


def _get_card_mask(frame: dict[str, Any], gv: np.ndarray) -> np.ndarray:
    if "card_mask" in frame:
        return np.asarray(frame["card_mask"], dtype=np.uint8)
    if "legal_card_mask" in frame:
        return np.asarray(frame["legal_card_mask"], dtype=np.uint8)
    mask = np.array([1, 0, 0, 0, 0], dtype=np.uint8)
    elixir = float(gv[G_ELIXIR]) * 10.0
    hand_ids = np.round(gv[G_HAND_IDS]).astype(int)
    hand_costs = gv[G_HAND_COSTS] * 10.0
    for i in range(4):
        cid = int(hand_ids[i])
        if cid >= 0:
            cost = float(CARD_COSTS.get(cid, hand_costs[i]))
            if cost <= elixir + 0.05:
                mask[1 + i] = 1
    return mask


def _get_tile_mask(frame: dict[str, Any], sp: np.ndarray) -> np.ndarray:
    if "tile_mask" in frame:
        return np.asarray(frame["tile_mask"], dtype=np.uint8)
    if "legal_tile_mask" in frame:
        return np.asarray(frame["legal_tile_mask"], dtype=np.uint8)
    return sp[13].reshape(8, 2, 12).min(axis=1).astype(np.uint8)


def _safe_legal_zone(tile_mask: np.ndarray, is_spell: bool) -> tuple[int, int]:
    """Return [5, 5] if legal (or spell), else the first legal tile, else [5, 5]."""
    r_fb, c_fb = SAFE_FALLBACK_ZONE
    if is_spell or int(tile_mask[r_fb, c_fb]) == 1:
        return r_fb, c_fb
    legal = np.argwhere(tile_mask > 0)
    if len(legal) > 0:
        return int(legal[0, 0]), int(legal[0, 1])
    return r_fb, c_fb


def _infer_zone_from_diffs(
    sp_a: np.ndarray,
    sp_b: np.ndarray,
    tile_mask: np.ndarray,
    is_spell: bool,
    rgb_a: np.ndarray | None = None,
    rgb_b: np.ndarray | None = None,
    arena_box: Sequence[float] = DEFAULT_ARENA_BOX,
) -> tuple[int, int]:
    """Infer [row, col] in 8x12 tactical grid from ally troop diff or RGB pixel diff."""
    rows, cols = TILE_MASK_SHAPE
    # 1. Strongest positive diff in ally troop channels spatial_grid[0:6]
    ally_diff = np.maximum(0.0, sp_b[0:6] - sp_a[0:6]).sum(axis=0)  # (16, 12)
    tactical_diff = ally_diff.reshape(rows, 2, cols).sum(axis=1)  # (8, 12)
    if not is_spell:
        tactical_diff = tactical_diff * (tile_mask > 0)
    if float(tactical_diff.max()) > 1e-4:
        r, c = np.unravel_index(int(np.argmax(tactical_diff)), (rows, cols))
        return int(r), int(c)

    # 2. Frame pixel diff mapped to the 8x12 arena grid
    if rgb_a is not None and rgb_b is not None and rgb_a.shape == rgb_b.shape:
        h, w = rgb_a.shape[:2]
        x0, y0, x1, y1 = arena_box
        ix0, ix1 = max(0, int(x0 * w)), min(w, int(x1 * w))
        iy0, iy1 = max(0, int(y0 * h)), min(h, int(y1 * h))
        if ix1 > ix0 and iy1 > iy0:
            crop_a = rgb_a[iy0:iy1, ix0:ix1].astype(np.float32)
            crop_b = rgb_b[iy0:iy1, ix0:ix1].astype(np.float32)
            pix_diff = np.abs(crop_b - crop_a).mean(axis=2)  # (Hc, Wc)
            grid_diff = cv2.resize(pix_diff, (cols, rows), interpolation=cv2.INTER_AREA)
            if not is_spell:
                grid_diff = grid_diff * (tile_mask > 0)
            if float(grid_diff.max()) > 5.0:
                r, c = np.unravel_index(int(np.argmax(grid_diff)), (rows, cols))
                return int(r), int(c)

    # 3. Safe legal fallback
    return _safe_legal_zone(tile_mask, is_spell=is_spell)


def infer_actions_from_frames(
    frames: Sequence[dict[str, Any]],
    raw_rgb_frames: Sequence[np.ndarray | None] | None = None,
    arena_box: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer (action_card_slot [N], action_zone_xy [N, 2]) from consecutive state frames.

    Between frame t and frame t+1 (with t+2 lookahead for late elixir drop):
    - Detects a play in slot s (head-1 index s+1 in 1..4) when hand slot s held a known
      card k in frame t, changed in frame t+1, and elixir dropped relative to regen by
      roughly k's cost.
    - Otherwise assigns wait (action_card_slot = 0, action_zone_xy = [0, 0]).
    - For played cards, infers action_zone_xy [row, col] from ally troop channel diff or
      RGB pixel diff masked to legal_tile_mask (troops) or all 96 tiles (spells), with a
      safe legal fallback [5, 5].
    """
    n = len(frames)
    card_slots = np.zeros((n,), dtype=np.int64)
    zone_xy = np.zeros((n, 2), dtype=np.int64)
    if n < 2:
        return card_slots, zone_xy

    box = tuple(arena_box) if arena_box is not None else load_arena_box()
    spatials = [_get_spatial(f) for f in frames]
    globals_ = [_get_global(f) for f in frames]
    card_masks = [_get_card_mask(f, gv) for f, gv in zip(frames, globals_)]
    tile_masks = [_get_tile_mask(f, sp) for f, sp in zip(frames, spatials)]

    for t in range(n - 1):
        gv_a = globals_[t]
        gv_b = globals_[t + 1]
        ids_a = np.round(gv_a[G_HAND_IDS]).astype(int)
        ids_b = np.round(gv_b[G_HAND_IDS]).astype(int)
        elixir_a = float(gv_a[G_ELIXIR]) * 10.0
        elixir_b = float(gv_b[G_ELIXIR]) * 10.0
        if t + 2 < n:
            elixir_c = float(globals_[t + 2][G_ELIXIR]) * 10.0
            min_elixir_after = min(elixir_b, elixir_c)
        else:
            min_elixir_after = elixir_b

        elixir_drop = elixir_a - min_elixir_after
        candidates: list[tuple[float, int, int]] = []
        for s in range(4):
            k = int(ids_a[s])
            now = int(ids_b[s])
            if k < 0 or now == k:
                continue
            cost = float(CARD_COSTS.get(k, round(float(gv_a[G_HAND_COSTS][s]) * 10.0)))
            if cost <= 0.0:
                continue
            # Allow ~1.0 elixir regen/rounding tolerance between consecutive 2 Hz frames.
            paid = (min_elixir_after <= elixir_a - cost + 1.05) and (elixir_drop >= max(0.5, cost - 1.25))
            affordable = bool(card_masks[t][s + 1]) or (elixir_a + 0.5 >= cost)
            if paid and affordable:
                err = abs(elixir_drop - cost)
                candidates.append((err, s, k))

        if not candidates:
            continue

        candidates.sort(key=lambda item: item[0])
        _, slot, card_id = candidates[0]
        is_spell = card_id in SPELL_IDS

        rgb_a = raw_rgb_frames[t] if raw_rgb_frames is not None and t < len(raw_rgb_frames) else frames[t].get("rgb")
        rgb_b = raw_rgb_frames[t + 1] if raw_rgb_frames is not None and (t + 1) < len(raw_rgb_frames) else frames[t + 1].get("rgb")

        r, c = _infer_zone_from_diffs(
            spatials[t],
            spatials[t + 1],
            tile_masks[t],
            is_spell=is_spell,
            rgb_a=rgb_a,
            rgb_b=rgb_b,
            arena_box=box,
        )
        card_slots[t] = slot + 1
        zone_xy[t, 0] = r
        zone_xy[t, 1] = c

    return card_slots, zone_xy


def _episode_win_target(globals_arr: np.ndarray) -> np.ndarray:
    """Compute per-episode win_target: 1.0 if ally HP sum > enemy HP sum at end, else 0.0."""
    last_gv = globals_arr[-1]
    ally_hp = float(last_gv[13:16].sum())
    enemy_hp = float(last_gv[16:19].sum())
    win = 1.0 if ally_hp > enemy_hp else 0.0
    return np.full((globals_arr.shape[0],), win, dtype=np.float32)


def _pack_episode(
    frames: Sequence[dict[str, Any]],
    card_slots: np.ndarray,
    zone_xy: np.ndarray,
    episode_id: int,
) -> dict[str, np.ndarray]:
    spatial = np.stack([_get_spatial(f) for f in frames], axis=0).astype(np.float32)
    glob = np.stack([_get_global(f) for f in frames], axis=0).astype(np.float32)
    card_mask = np.stack([_get_card_mask(f, gv) for f, gv in zip(frames, glob)], axis=0).astype(np.uint8)
    tile_mask = np.stack([_get_tile_mask(f, sp) for f, sp in zip(frames, spatial)], axis=0).astype(np.uint8)
    n = spatial.shape[0]
    ep_arr = np.full((n,), int(episode_id), dtype=np.int64)
    win_arr = _episode_win_target(glob)
    return {
        "spatial_grid": spatial,
        "global_vector": glob,
        "legal_card_mask": card_mask,
        "legal_tile_mask": tile_mask,
        "action_card_slot": card_slots.astype(np.int64).reshape(n),
        "action_zone_xy": zone_xy.astype(np.int64).reshape(n, 2),
        "episode_id": ep_arr,
        "win_target": win_arr,
    }


def _extract_video_episode(
    video_path: Path,
    episode_id: int,
    fps: float,
    min_frames: int,
    extractor_cls: Any,
    detect_units: bool = True,
    arena_box: Sequence[float] | None = None,
) -> dict[str, np.ndarray] | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[prepare] warning: could not open video {video_path}")
        return None

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(native_fps) or native_fps <= 0.0:
            native_fps = 30.0
        target_fps = max(0.1, float(fps))

        extractor = extractor_cls(detect_units=detect_units)
        states: list[dict[str, Any]] = []
        rgb_frames: list[np.ndarray] = []

        frame_idx = 0
        next_sample_idx = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            t_sec = frame_idx / native_fps
            if t_sec + 1e-6 >= next_sample_idx / target_fps:
                ret, bgr = cap.retrieve()
                if ret and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    state = extractor(rgb)
                    if state is not None:
                        states.append(state)
                        rgb_frames.append(rgb)
                while (next_sample_idx / target_fps) <= t_sec + 1e-6:
                    next_sample_idx += 1
            frame_idx += 1
    finally:
        cap.release()

    if len(states) < min_frames:
        print(
            f"[prepare] skipping {video_path.name}: only {len(states)} valid match frames "
            f"(< min_frames={min_frames})"
        )
        return None

    card_slots, zone_xy = infer_actions_from_frames(states, raw_rgb_frames=rgb_frames, arena_box=arena_box)
    return _pack_episode(states, card_slots, zone_xy, episode_id)


def _extract_folder_episode(
    folder: Path,
    episode_id: int,
    min_frames: int,
    arena_box: Sequence[float] | None = None,
) -> dict[str, np.ndarray] | None:
    states_path = folder / "states.jsonl"
    taps_path = folder / "taps.jsonl"

    try:
        from data import state_action_inferrer as sai
    except ImportError:
        sai = None

    if sai is not None:
        try:
            state_frames = sai.load_states(states_path)
        except (TypeError, ValueError, KeyError):
            state_frames = sai.load_states(states_path, stamp="1.1.0")
        if len(state_frames) < min_frames:
            print(
                f"[prepare] skipping {folder.name}: only {len(state_frames)} states "
                f"(< min_frames={min_frames})"
            )
            return None

        taps = sai.load_taps(taps_path) if taps_path.is_file() else []
        box = tuple(arena_box) if arena_box is not None else load_arena_box()
        result = sai.infer(state_frames, taps=taps, arena=box)

        frame_dicts = [
            {
                "spatial_grid": f.spatial_grid,
                "global_vector": f.global_vector,
                "legal_card_mask": f.legal_card_mask,
                "legal_tile_mask": f.legal_tile_mask,
            }
            for f in state_frames
        ]

        n = len(frame_dicts)
        card_slots = np.zeros((n,), dtype=np.int64)
        zone_xy = np.zeros((n, 2), dtype=np.int64)
        for lbl in result.labels:
            idx = int(lbl.index)
            if not (0 <= idx < n):
                continue
            card_slots[idx] = int(lbl.action_card_slot)
            if lbl.action_card_slot > 0:
                if lbl.action_zone_xy is not None:
                    zone_xy[idx, 0] = int(lbl.action_zone_xy[0])
                    zone_xy[idx, 1] = int(lbl.action_zone_xy[1])
                else:
                    # Fallback when taps.jsonl is absent or missed this play
                    is_spell = (lbl.card_id in SPELL_IDS) if lbl.card_id is not None else False
                    sp_a = frame_dicts[idx]["spatial_grid"]
                    sp_b = frame_dicts[min(idx + 1, n - 1)]["spatial_grid"]
                    r, c = _infer_zone_from_diffs(
                        sp_a,
                        sp_b,
                        frame_dicts[idx]["legal_tile_mask"],
                        is_spell=is_spell,
                        arena_box=box,
                    )
                    zone_xy[idx, 0] = r
                    zone_xy[idx, 1] = c

        return _pack_episode(frame_dicts, card_slots, zone_xy, episode_id)

    # Direct fallback if state_action_inferrer is unavailable
    import base64

    frame_dicts = []
    for line in states_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        sp = np.frombuffer(base64.b64decode(msg["spatial_grid_b64"]), dtype=np.float32).reshape(14, 16, 12)
        gv = np.asarray(msg["global_vector"], dtype=np.float32)
        cm = np.asarray(msg["legal_card_mask"], dtype=np.uint8)
        tm = np.frombuffer(base64.b64decode(msg["legal_tile_mask_b64"]), dtype=np.uint8).reshape(8, 12)
        frame_dicts.append(
            {
                "spatial_grid": sp,
                "global_vector": gv,
                "legal_card_mask": cm,
                "legal_tile_mask": tm,
            }
        )

    if len(frame_dicts) < min_frames:
        print(
            f"[prepare] skipping {folder.name}: only {len(frame_dicts)} states "
            f"(< min_frames={min_frames})"
        )
        return None

    card_slots, zone_xy = infer_actions_from_frames(frame_dicts, arena_box=arena_box)
    return _pack_episode(frame_dicts, card_slots, zone_xy, episode_id)


def discover_sources(input_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return sorted (video_files, recorded_folders) under input_dir."""
    if not input_dir.exists():
        return [], []
    videos = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    folders = sorted(
        p.parent for p in input_dir.rglob("states.jsonl") if p.is_file()
    )
    return videos, folders


def prepare_recordings(
    input_dir: str | Path,
    out_path: str | Path,
    fps: float = 2.0,
    min_frames: int = 10,
    detect_units: bool = True,
    extractor_cls: Any = None,
) -> dict[str, Any]:
    """Process all videos and match folders in input_dir and save a compressed .npz."""
    in_root = Path(input_dir)
    dst = Path(out_path)
    videos, folders = discover_sources(in_root)

    episodes: list[dict[str, np.ndarray]] = []
    videos_ok = 0
    folders_ok = 0
    ep_id = 0
    arena_box = load_arena_box()

    if videos:
        if extractor_cls is None:
            from vision.state_extractor import Extractor

            extractor_cls = Extractor
        for vp in videos:
            ep = _extract_video_episode(
                vp,
                episode_id=ep_id,
                fps=fps,
                min_frames=min_frames,
                extractor_cls=extractor_cls,
                detect_units=detect_units,
                arena_box=arena_box,
            )
            if ep is not None:
                episodes.append(ep)
                videos_ok += 1
                ep_id += 1

    for folder in folders:
        ep = _extract_folder_episode(
            folder,
            episode_id=ep_id,
            min_frames=min_frames,
            arena_box=arena_box,
        )
        if ep is not None:
            episodes.append(ep)
            folders_ok += 1
            ep_id += 1

    if not episodes:
        return {
            "videos_found": len(videos),
            "folders_found": len(folders),
            "videos_processed": 0,
            "folders_processed": 0,
            "total_frames": 0,
            "play_frames": 0,
            "wait_frames": 0,
            "out_path": str(dst),
            "out_bytes": 0,
        }

    keys = (
        "spatial_grid",
        "global_vector",
        "legal_card_mask",
        "legal_tile_mask",
        "action_card_slot",
        "action_zone_xy",
        "episode_id",
        "win_target",
    )
    merged = {k: np.concatenate([ep[k] for ep in episodes], axis=0) for k in keys}

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **merged)

    total_frames = int(merged["action_card_slot"].shape[0])
    play_frames = int((merged["action_card_slot"] > 0).sum())
    wait_frames = total_frames - play_frames
    out_bytes = int(dst.stat().st_size)

    return {
        "videos_found": len(videos),
        "folders_found": len(folders),
        "videos_processed": videos_ok,
        "folders_processed": folders_ok,
        "total_frames": total_frames,
        "play_frames": play_frames,
        "wait_frames": wait_frames,
        "out_path": str(dst),
        "out_bytes": out_bytes,
    }


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw match screen recordings and recorded match folders into a BC .npz dataset."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing raw video files (.mp4/.mkv/.mov/.avi) and/or recorded match folders (states.jsonl).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output compressed .npz dataset path.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Target frame sampling rate in Hz for video files (default: 2.0).",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=10,
        help="Minimum valid match frames required to keep an episode (default: 10).",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit with code 0 instead of 1 when no valid match frames are found.",
    )
    parser.add_argument(
        "--no-detect-units",
        action="store_true",
        help="Disable vision troop detection during video extraction.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = prepare_recordings(
        input_dir=args.input_dir,
        out_path=args.out,
        fps=args.fps,
        min_frames=args.min_frames,
        detect_units=not args.no_detect_units,
    )

    if summary["total_frames"] == 0:
        print(
            f"[prepare] No valid match frames found in {args.input_dir} "
            f"(videos_found={summary['videos_found']}, folders_found={summary['folders_found']}). "
            "Drop .mp4/.mkv/.mov/.avi match recordings or states.jsonl folders there and re-run."
        )
        return 0 if args.allow_empty else 1

    print(
        "[prepare] Summary:\n"
        f"  videos processed : {summary['videos_processed']} / {summary['videos_found']}\n"
        f"  folders processed: {summary['folders_processed']} / {summary['folders_found']}\n"
        f"  total frames     : {summary['total_frames']}\n"
        f"  play vs wait     : {summary['play_frames']} play / {summary['wait_frames']} wait\n"
        f"  output file      : {summary['out_path']} ({_format_size(summary['out_bytes'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
