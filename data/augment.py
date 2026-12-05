"""Muse 8 GB RAM safe left-right arena mirror augmentation and wait/play balancing.

Implements exact horizontal mirror symmetry for the canonical Clash Royale state
and action contract in ``contracts/state_schema.json``:
- Spatial grid ``[14, 16, 12]`` or stacked ``[56, 16, 12]``: flipped along axis 2.
- Global vector ``[20]``: swaps ally left/right princess tower HP (13 <-> 14)
  and enemy left/right princess tower HP (16 <-> 17).
- Tactical action zone ``[row, col]`` on ``[8, 12]``: flips column ``c -> 11 - c``.
- Legal tile mask ``[8, 12]`` and heatmaps ``[8, 12]``: flipped along last axis.
- docs/DATA_FORMAT.md training files (``spatial``, ``global_vec``, ``zone_label``,
  flat ``zone_mask`` ``[96]``) get the same transforms; ``zone_label`` is left
  as stored on wait frames (``card_label == 0``), where it is ignored.

CLI examples:
    python -m data.augment --verify-flip-symmetry
    python -m data.augment --input in.npz --output out.npz --weights-out weights.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import StateFrame, Validators  # noqa: E402

TACTICAL_ROWS, TACTICAL_COLS = Validators.TILE_MASK_SHAPE
SPATIAL_CHANNELS, SPATIAL_ROWS, SPATIAL_COLS = Validators.SPATIAL_SHAPE
GLOBAL_DIM = Validators.GLOBAL_SHAPE[0]
NUM_CARD_CHOICES = Validators.CARD_MASK_SHAPE[0]

# Global vector tower HP indices from contracts/state_schema.json.
ALLY_LEFT_TOWER_IDX = 13
ALLY_RIGHT_TOWER_IDX = 14
ALLY_KING_TOWER_IDX = 15
ENEMY_LEFT_TOWER_IDX = 16
ENEMY_RIGHT_TOWER_IDX = 17
ENEMY_KING_TOWER_IDX = 18

# Threshold above which augment_npz_dataset stages arrays in temp disk memmaps
# so Muse (8 GB RAM) stays well below memory limits.
_MEMMAP_THRESHOLD_BYTES = 64 * 1024 * 1024

_SPATIAL_KEYS = frozenset({"spatial_grid", "stacked_spatial", "spatial", "obs_spatial"})
_GLOBAL_KEYS = frozenset({"global_vector", "global_vec", "glob", "obs_global"})
_TILE_MASK_KEYS = frozenset({"legal_tile_mask", "tile_mask", "heatmap_8x12"})
_FLAT_ZONE_MASK_KEYS = frozenset({"zone_mask"})
_ZONE_XY_KEYS = frozenset({"action_zone_xy", "zone_xy"})
_ZONE_INDEX_OR_XY_KEYS = frozenset({"action_zone_idx", "action_zone", "zone_action", "zone_target", "zone_label"})
_CARD_ACTION_KEYS = ("action_card_slot", "card_action", "card_target", "slot", "card_label")


def mirror_spatial_grid_lr(grid: np.ndarray) -> np.ndarray:
    """Flip spatial grid left-to-right along the horizontal width axis.

    Supports single-frame ``[14, 16, 12]``, stacked ``[56, 16, 12]``, or batched
    ``[N, C, 16, 12]`` arrays.
    """
    arr = np.asarray(grid)
    if arr.ndim == 3:
        if arr.shape[1:] != (SPATIAL_ROWS, SPATIAL_COLS) or arr.shape[0] % SPATIAL_CHANNELS != 0:
            raise ValueError(
                f"spatial grid must have shape (14*k, {SPATIAL_ROWS}, {SPATIAL_COLS}), got {arr.shape}"
            )
        return np.ascontiguousarray(arr[:, :, ::-1])
    if arr.ndim == 4:
        if arr.shape[2:] != (SPATIAL_ROWS, SPATIAL_COLS) or arr.shape[1] % SPATIAL_CHANNELS != 0:
            raise ValueError(
                f"batched spatial grid must have shape (N, 14*k, {SPATIAL_ROWS}, {SPATIAL_COLS}), got {arr.shape}"
            )
        return np.ascontiguousarray(arr[:, :, :, ::-1])
    raise ValueError(f"expected 3D or 4D spatial grid, got ndim={arr.ndim}")


def mirror_global_vector_lr(global_vector: np.ndarray) -> np.ndarray:
    """Swap left/right princess tower HP indices (13<->14, 16<->17).

    Supports single ``[20]`` or batched ``[N, 20]`` arrays.
    """
    arr = np.array(global_vector, copy=True)
    if arr.ndim == 1:
        if arr.shape != (GLOBAL_DIM,):
            raise ValueError(f"global_vector must have shape ({GLOBAL_DIM},), got {arr.shape}")
        arr[ALLY_LEFT_TOWER_IDX], arr[ALLY_RIGHT_TOWER_IDX] = (
            arr[ALLY_RIGHT_TOWER_IDX],
            arr[ALLY_LEFT_TOWER_IDX],
        )
        arr[ENEMY_LEFT_TOWER_IDX], arr[ENEMY_RIGHT_TOWER_IDX] = (
            arr[ENEMY_RIGHT_TOWER_IDX],
            arr[ENEMY_LEFT_TOWER_IDX],
        )
        return arr
    if arr.ndim == 2:
        if arr.shape[1] != GLOBAL_DIM:
            raise ValueError(f"batched global_vector must have shape (N, {GLOBAL_DIM}), got {arr.shape}")
        arr[:, [ALLY_LEFT_TOWER_IDX, ALLY_RIGHT_TOWER_IDX]] = arr[
            :, [ALLY_RIGHT_TOWER_IDX, ALLY_LEFT_TOWER_IDX]
        ]
        arr[:, [ENEMY_LEFT_TOWER_IDX, ENEMY_RIGHT_TOWER_IDX]] = arr[
            :, [ENEMY_RIGHT_TOWER_IDX, ENEMY_LEFT_TOWER_IDX]
        ]
        return arr
    raise ValueError(f"expected 1D or 2D global_vector, got ndim={arr.ndim}")


def mirror_tile_mask_lr(tile_mask: np.ndarray) -> np.ndarray:
    """Flip an ``[8, 12]`` or ``[N, 8, 12]`` tile mask or heatmap horizontally."""
    arr = np.asarray(tile_mask)
    if arr.ndim == 2:
        if arr.shape != (TACTICAL_ROWS, TACTICAL_COLS):
            raise ValueError(f"tile_mask must have shape {(TACTICAL_ROWS, TACTICAL_COLS)}, got {arr.shape}")
        return np.ascontiguousarray(arr[:, ::-1])
    if arr.ndim == 3:
        if arr.shape[1:] != (TACTICAL_ROWS, TACTICAL_COLS):
            raise ValueError(
                f"batched tile_mask must have shape (N, {TACTICAL_ROWS}, {TACTICAL_COLS}), got {arr.shape}"
            )
        return np.ascontiguousarray(arr[:, :, ::-1])
    raise ValueError(f"expected 2D or 3D tile_mask, got ndim={arr.ndim}")


def mirror_flat_zone_mask_lr(zone_mask: np.ndarray) -> np.ndarray:
    """Flip a flat ``[96]`` or ``[N, 96]`` zone mask (index ``row * 12 + col``) horizontally."""
    arr = np.asarray(zone_mask)
    if arr.ndim not in (1, 2) or arr.shape[-1] != TACTICAL_ROWS * TACTICAL_COLS:
        raise ValueError(f"flat zone_mask must have shape ([N,] {TACTICAL_ROWS * TACTICAL_COLS}), got {arr.shape}")
    grid = arr.reshape(*arr.shape[:-1], TACTICAL_ROWS, TACTICAL_COLS)
    return np.ascontiguousarray(grid[..., ::-1]).reshape(arr.shape)


def mirror_zone_xy_lr(zone_xy: Any) -> np.ndarray | list[int]:
    """Flip tactical column ``c -> 11 - c`` on ``[row, col]`` or ``[N, 2]``."""
    is_list = isinstance(zone_xy, (list, tuple))
    arr = np.array(zone_xy, copy=True)
    if arr.ndim == 1:
        if arr.shape != (2,):
            raise ValueError(f"zone_xy must have shape (2,), got {arr.shape}")
        row, col = int(arr[0]), int(arr[1])
        if not (0 <= row < TACTICAL_ROWS and 0 <= col < TACTICAL_COLS):
            raise ValueError(f"zone_xy out of bounds: [{row}, {col}]")
        arr[1] = (TACTICAL_COLS - 1) - col
        return [int(arr[0]), int(arr[1])] if is_list else arr
    if arr.ndim == 2:
        if arr.shape[1] != 2:
            raise ValueError(f"batched zone_xy must have shape (N, 2), got {arr.shape}")
        if arr.size:
            if int(arr[:, 0].min()) < 0 or int(arr[:, 0].max()) >= TACTICAL_ROWS:
                raise ValueError("batched zone_xy row out of bounds")
            if int(arr[:, 1].min()) < 0 or int(arr[:, 1].max()) >= TACTICAL_COLS:
                raise ValueError("batched zone_xy col out of bounds")
            arr[:, 1] = (TACTICAL_COLS - 1) - arr[:, 1]
        return arr
    raise ValueError(f"expected 1D or 2D zone_xy, got ndim={arr.ndim}")


def mirror_zone_index_lr(zone_idx: int | np.ndarray) -> int | np.ndarray:
    """Flip flat tactical zone index ``row * 12 + col`` -> ``row * 12 + (11 - col)``."""
    total_zones = TACTICAL_ROWS * TACTICAL_COLS
    if np.ndim(zone_idx) == 0:
        idx = int(zone_idx)
        if not 0 <= idx < total_zones:
            raise ValueError(f"zone_idx out of bounds: {idx}")
        row, col = divmod(idx, TACTICAL_COLS)
        return row * TACTICAL_COLS + ((TACTICAL_COLS - 1) - col)
    arr = np.asarray(zone_idx)
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= total_zones):
        raise ValueError("zone_idx array contains out-of-bounds entries")
    rows = arr // TACTICAL_COLS
    cols = arr % TACTICAL_COLS
    return (rows * TACTICAL_COLS + ((TACTICAL_COLS - 1) - cols)).astype(arr.dtype, copy=False)


def mirror_zone_label_lr(zone_label: int | np.ndarray, card_label: int | np.ndarray) -> int | np.ndarray:
    """Mirror docs/DATA_FORMAT.md ``zone_label`` on play frames; wait frames (``card_label == 0``) keep their stored value."""
    if np.ndim(zone_label) == 0:
        return mirror_zone_index_lr(zone_label) if int(card_label) != 0 else zone_label
    out = np.array(zone_label, copy=True)
    play = np.asarray(card_label) != 0
    out[play] = mirror_zone_index_lr(out[play])
    return out


def mirror_sample_lr(
    sample_or_spatial: Mapping[str, Any] | StateFrame | np.ndarray,
    global_vector: np.ndarray | None = None,
    *,
    action_zone_xy: Any = None,
    legal_tile_mask: np.ndarray | None = None,
    action_zone_idx: int | None = None,
) -> dict[str, Any] | StateFrame:
    """Left-right horizontal arena mirror for one sample.

    Accepts:
    - A ``Mapping`` containing schema keys (e.g. ``spatial_grid``, ``global_vector``,
      and optional ``legal_tile_mask``, ``action_zone_xy``, ``action_zone_idx``,
      ``heatmap_8x12``, ``grid_col``). Returns a new mirrored ``dict``.
    - A ``StateFrame``. Returns a mirrored ``StateFrame``.
    - Positional ``(spatial_grid, global_vector, ...)``. Returns a mirrored ``dict``.
    """
    if isinstance(sample_or_spatial, StateFrame):
        frame = sample_or_spatial
        return StateFrame(
            timestamp_ms=frame.timestamp_ms,
            source=frame.source,
            spatial_grid=mirror_spatial_grid_lr(frame.spatial_grid).astype(np.float32, copy=False),
            global_vector=mirror_global_vector_lr(frame.global_vector).astype(np.float32, copy=False),
            legal_card_mask=np.array(frame.legal_card_mask, dtype=np.uint8, copy=True),
            legal_tile_mask=mirror_tile_mask_lr(frame.legal_tile_mask).astype(np.uint8, copy=False),
        )

    if isinstance(sample_or_spatial, Mapping):
        out: dict[str, Any] = {}
        for key, value in sample_or_spatial.items():
            if value is None:
                out[key] = None
            elif key in _SPATIAL_KEYS:
                out[key] = mirror_spatial_grid_lr(value)
            elif key in _GLOBAL_KEYS:
                out[key] = mirror_global_vector_lr(value)
            elif key in _TILE_MASK_KEYS:
                out[key] = mirror_tile_mask_lr(value)
            elif key in _FLAT_ZONE_MASK_KEYS:
                out[key] = mirror_flat_zone_mask_lr(value)
            elif key == "zone_label" and sample_or_spatial.get("card_label") is not None:
                out[key] = mirror_zone_label_lr(value, sample_or_spatial["card_label"])
            elif key in _ZONE_XY_KEYS:
                out[key] = mirror_zone_xy_lr(value)
            elif key in _ZONE_INDEX_OR_XY_KEYS:
                arr = np.asarray(value)
                if arr.ndim >= 1 and arr.shape[-1] == 2:
                    out[key] = mirror_zone_xy_lr(value)
                else:
                    out[key] = mirror_zone_index_lr(value)
            elif key == "grid_col":
                out[key] = (TACTICAL_COLS - 1) - int(value)
            elif isinstance(value, np.ndarray):
                out[key] = value.copy()
            else:
                out[key] = value
        return out

    if global_vector is None:
        raise TypeError("global_vector is required when passing spatial_grid directly")

    result: dict[str, Any] = {
        "spatial_grid": mirror_spatial_grid_lr(sample_or_spatial),
        "global_vector": mirror_global_vector_lr(global_vector),
    }
    if action_zone_xy is not None:
        result["action_zone_xy"] = mirror_zone_xy_lr(action_zone_xy)
    if legal_tile_mask is not None:
        result["legal_tile_mask"] = mirror_tile_mask_lr(legal_tile_mask)
    if action_zone_idx is not None:
        result["action_zone_idx"] = mirror_zone_index_lr(action_zone_idx)
    return result


def verify_flip_symmetry() -> bool:
    """Run mathematical and contract checks verifying exact horizontal mirror symmetry."""
    rng = np.random.default_rng(2026)

    # 1. Single-frame [14, 16, 12] grid with asymmetric units and tower markers.
    spatial = np.zeros(Validators.SPATIAL_SHAPE, dtype=np.float32)
    spatial[:12] = rng.uniform(0.0, 1.0, size=(12, SPATIAL_ROWS, SPATIAL_COLS)).astype(np.float32)
    spatial[12, 14, 2] = 0.82  # ally left tower cell
    spatial[12, 14, 9] = 0.37  # ally right tower cell
    spatial[12, 1, 2] = 0.91   # enemy left tower cell
    spatial[12, 1, 9] = 0.44   # enemy right tower cell
    spatial[12, 15, 5] = 1.00  # ally king
    spatial[12, 0, 5] = 1.00   # enemy king
    spatial[13, 8:, :] = 1.0
    spatial[13, 8:10, 0:3] = 0.0  # asymmetric blocked corner

    gvec = np.zeros(GLOBAL_DIM, dtype=np.float32)
    gvec[0] = 0.7
    gvec[1] = 0.25
    gvec[4:8] = [0, 1, 2, 6]
    gvec[8:12] = [Validators.CARD_COSTS[int(c)] / 10.0 for c in gvec[4:8]]
    gvec[12] = 4
    gvec[13] = 0.82  # ally left
    gvec[14] = 0.37  # ally right
    gvec[15] = 1.00  # ally king
    gvec[16] = 0.91  # enemy left
    gvec[17] = 0.44  # enemy right
    gvec[18] = 1.00  # enemy king
    gvec[19] = 0.3

    tile_mask = spatial[13].reshape(TACTICAL_ROWS, 2, TACTICAL_COLS).min(axis=1).astype(np.uint8)
    card_mask = Validators.expected_card_mask(gvec)

    sample = {
        "spatial_grid": spatial,
        "global_vector": gvec,
        "legal_card_mask": card_mask,
        "legal_tile_mask": tile_mask,
        "action_card_slot": 2,
        "action_zone_xy": [5, 2],
        "action_zone_idx": 5 * TACTICAL_COLS + 2,
    }
    mirrored = mirror_sample_lr(sample)
    roundtrip = mirror_sample_lr(mirrored)

    # Exact tower cell and global vector swaps.
    assert np.isclose(mirrored["spatial_grid"][12, 14, 9], 0.82), "ally left tower cell did not mirror to col 9"
    assert np.isclose(mirrored["spatial_grid"][12, 14, 2], 0.37), "ally right tower cell did not mirror to col 2"
    assert np.isclose(mirrored["spatial_grid"][12, 1, 9], 0.91), "enemy left tower cell did not mirror to col 9"
    assert np.isclose(mirrored["spatial_grid"][12, 1, 2], 0.44), "enemy right tower cell did not mirror to col 2"
    assert np.isclose(mirrored["global_vector"][13], 0.37), "global[13] did not receive right ally tower HP"
    assert np.isclose(mirrored["global_vector"][14], 0.82), "global[14] did not receive left ally tower HP"
    assert np.isclose(mirrored["global_vector"][15], 1.00), "ally king HP changed"
    assert np.isclose(mirrored["global_vector"][16], 0.44), "global[16] did not receive right enemy tower HP"
    assert np.isclose(mirrored["global_vector"][17], 0.91), "global[17] did not receive left enemy tower HP"
    assert np.isclose(mirrored["global_vector"][18], 1.00), "enemy king HP changed"

    # Tactical zone and tile mask consistency.
    assert mirrored["action_zone_xy"] == [5, 9], f"expected [5, 9], got {mirrored['action_zone_xy']}"
    assert mirrored["action_zone_idx"] == 5 * TACTICAL_COLS + 9
    expected_tile_mask = mirrored["spatial_grid"][13].reshape(TACTICAL_ROWS, 2, TACTICAL_COLS).min(axis=1).astype(np.uint8)
    assert np.array_equal(mirrored["legal_tile_mask"], expected_tile_mask), "mirrored tile_mask diverges from spatial[13]"

    # Involution (double mirror == identity).
    assert np.array_equal(roundtrip["spatial_grid"], spatial), "spatial grid double mirror not exact identity"
    assert np.array_equal(roundtrip["global_vector"], gvec), "global vector double mirror not exact identity"
    assert np.array_equal(roundtrip["legal_tile_mask"], tile_mask), "tile mask double mirror not exact identity"
    assert roundtrip["action_zone_xy"] == [5, 2]
    assert roundtrip["action_zone_idx"] == 5 * TACTICAL_COLS + 2

    # 2. Exhaustive 96-zone symmetry check.
    for row in range(TACTICAL_ROWS):
        for col in range(TACTICAL_COLS):
            mr, mc = mirror_zone_xy_lr([row, col])
            assert mr == row and mc == (TACTICAL_COLS - 1) - col
            idx = row * TACTICAL_COLS + col
            midx = mirror_zone_index_lr(idx)
            assert midx == mr * TACTICAL_COLS + mc
            assert mirror_zone_index_lr(midx) == idx

    # 3. 4-frame stacked [56, 16, 12] grid involution.
    stacked = rng.uniform(0.0, 1.0, size=(SPATIAL_CHANNELS * 4, SPATIAL_ROWS, SPATIAL_COLS)).astype(np.float32)
    stacked_m = mirror_spatial_grid_lr(stacked)
    assert stacked_m.shape == stacked.shape
    assert np.array_equal(stacked_m[:, :, 0], stacked[:, :, -1])
    assert np.array_equal(mirror_spatial_grid_lr(stacked_m), stacked)

    # 4. Mirrored StateFrame passes strict contract validator.
    frame = StateFrame(
        timestamp_ms=1000,
        source="local_sim",
        spatial_grid=spatial,
        global_vector=gvec,
        legal_card_mask=card_mask,
        legal_tile_mask=tile_mask,
    )
    mirrored_frame = mirror_sample_lr(frame)
    encoded = Validators.encode_state_message(mirrored_frame)
    Validators.validate_state_message(encoded)
    return True


def compute_wait_play_class_weights(
    action_card_slots: np.ndarray | list[int],
    num_classes: int = NUM_CARD_CHOICES,
    max_weight: float = 10.0,
) -> dict[str, Any]:
    """Compute inverse-frequency balanced weights to counter wait_noop class dominance.

    Slot 0 is ``wait_noop``; slots ``1..4`` are hand card plays.
    Returns both 5-class CrossEntropy weights (normalized so present classes average
    1.0 and capped at ``max_weight``) and binary wait-vs-play summary weights.
    """
    arr = np.asarray(action_card_slots, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        raise ValueError("action_card_slots must not be empty")
    if int(arr.min()) < 0 or int(arr.max()) >= num_classes:
        raise ValueError(f"action_card_slots must be in [0, {num_classes - 1}]")

    counts = np.bincount(arr, minlength=num_classes).astype(np.int64)
    total = int(arr.size)
    present = counts > 0
    num_present = int(present.sum())

    raw_weights = np.zeros(num_classes, dtype=np.float64)
    for cls_idx in range(num_classes):
        if counts[cls_idx] > 0:
            raw_weights[cls_idx] = total / (num_present * float(counts[cls_idx]))

    # Normalize present class weights so their mean is 1.0, then cap extremes.
    if num_present > 0:
        mean_present = float(raw_weights[present].mean())
        if mean_present > 0:
            raw_weights[present] /= mean_present
    capped_weights = np.minimum(raw_weights, float(max_weight))

    wait_count = int(counts[0])
    play_count = int(total - wait_count)
    wait_weight = min(float(max_weight), total / (2.0 * wait_count)) if wait_count > 0 else 0.0
    play_weight = min(float(max_weight), total / (2.0 * play_count)) if play_count > 0 else 0.0

    return {
        "num_classes": int(num_classes),
        "total_samples": total,
        "counts": [int(c) for c in counts.tolist()],
        "class_weights": [round(float(w), 6) for w in capped_weights.tolist()],
        "wait_count": wait_count,
        "play_count": play_count,
        "wait_fraction": round(wait_count / total, 6),
        "play_fraction": round(play_count / total, 6),
        "wait_play_weights": {
            "wait": round(wait_weight, 6),
            "play": round(play_weight, 6),
        },
        "max_weight": float(max_weight),
    }


def _transform_chunk(key: str, chunk: np.ndarray, card_label: np.ndarray | None = None) -> np.ndarray:
    """Mirror a batch slice of a dataset array according to its canonical key.

    ``card_label`` (same slice) keeps ``zone_label`` unchanged on wait frames.
    """
    if key == "zone_label" and card_label is not None:
        return mirror_zone_label_lr(chunk, card_label)
    if key in _SPATIAL_KEYS:
        return mirror_spatial_grid_lr(chunk)
    if key in _GLOBAL_KEYS:
        return mirror_global_vector_lr(chunk)
    if key in _TILE_MASK_KEYS:
        return mirror_tile_mask_lr(chunk)
    if key in _FLAT_ZONE_MASK_KEYS:
        return mirror_flat_zone_mask_lr(chunk)
    if key in _ZONE_XY_KEYS:
        return mirror_zone_xy_lr(chunk)
    if key in _ZONE_INDEX_OR_XY_KEYS:
        if chunk.ndim == 2 and chunk.shape[1] == 2:
            return mirror_zone_xy_lr(chunk)
        return mirror_zone_index_lr(chunk)
    if key == "grid_col":
        return ((TACTICAL_COLS - 1) - chunk).astype(chunk.dtype, copy=False)
    return chunk


def _infer_sample_count(npz: Any) -> int:
    for candidate in ("spatial_grid", "stacked_spatial", "global_vector", "action_card_slot"):
        if candidate in npz.files:
            arr = npz[candidate]
            if arr.ndim >= 1:
                return int(arr.shape[0])
    for key in npz.files:
        arr = npz[key]
        if arr.ndim >= 1:
            return int(arr.shape[0])
    raise ValueError("input npz has no per-sample arrays")


def augment_npz_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    weights_out: str | Path | None = None,
    chunk_size: int = 2048,
    compressed: bool = True,
    max_weight: float = 10.0,
) -> dict[str, Any]:
    """Double an ``.npz`` dataset with exact left-right mirrored trajectories.

    Streams in ``chunk_size`` slices and uses disk-backed memmaps whenever the
    output exceeds 64 MB so Muse (8 GB RAM) never runs out of memory.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"input dataset not found: {in_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    weights_info: dict[str, Any] | None = None

    with np.load(in_path, allow_pickle=False) as npz:
        n_samples = _infer_sample_count(npz)
        if n_samples == 0:
            raise ValueError(f"input dataset has 0 samples: {in_path}")

        total_out_bytes = 0
        shapes_dtypes: dict[str, tuple[tuple[int, ...], np.dtype, bool]] = {}
        for key in npz.files:
            arr = npz[key]
            is_per_sample = arr.ndim >= 1 and arr.shape[0] == n_samples
            out_shape = (n_samples * 2, *arr.shape[1:]) if is_per_sample else arr.shape
            shapes_dtypes[key] = (out_shape, arr.dtype, is_per_sample)
            total_out_bytes += int(np.prod(out_shape)) * arr.dtype.itemsize

        use_memmap = total_out_bytes > _MEMMAP_THRESHOLD_BYTES

        with tempfile.TemporaryDirectory(prefix="clash_aug_") as tmpdir:
            tmp_root = Path(tmpdir)
            out_arrays: dict[str, np.ndarray] = {}
            card_labels = npz["card_label"] if "card_label" in npz.files else None

            for key, (out_shape, dtype, is_per_sample) in shapes_dtypes.items():
                src = npz[key]
                if not is_per_sample:
                    out_arrays[key] = np.array(src, copy=True)
                    continue

                if use_memmap:
                    buf: np.ndarray = np.memmap(
                        tmp_root / f"{key}.dat",
                        dtype=dtype,
                        mode="w+",
                        shape=out_shape,
                    )
                else:
                    buf = np.empty(out_shape, dtype=dtype)

                for start in range(0, n_samples, chunk_size):
                    end = min(n_samples, start + chunk_size)
                    chunk = src[start:end]
                    buf[start:end] = chunk
                    labels = None if card_labels is None else card_labels[start:end]
                    buf[n_samples + start : n_samples + end] = _transform_chunk(key, chunk, labels)

                if isinstance(buf, np.memmap):
                    buf.flush()
                out_arrays[key] = buf

            action_key = next((k for k in _CARD_ACTION_KEYS if k in out_arrays), None)
            if action_key is not None:
                weights_info = compute_wait_play_class_weights(
                    out_arrays[action_key],
                    num_classes=NUM_CARD_CHOICES,
                    max_weight=max_weight,
                )

            saver = np.savez_compressed if compressed else np.savez
            saver(out_path, **out_arrays)

            # Release memmaps explicitly before TemporaryDirectory cleanup on Windows.
            for arr in out_arrays.values():
                if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
                    arr._mmap.close()
            out_arrays.clear()

    weights_path_str: str | None = None
    if weights_out is not None:
        if weights_info is None:
            raise ValueError(
                f"weights_out requested but input dataset lacks a card action array ({_CARD_ACTION_KEYS})"
            )
        w_path = Path(weights_out)
        w_path.parent.mkdir(parents=True, exist_ok=True)
        w_path.write_text(json.dumps(weights_info, indent=2) + "\n", encoding="utf-8")
        weights_path_str = str(w_path)

    return {
        "input_samples": n_samples,
        "output_samples": n_samples * 2,
        "output_path": str(out_path),
        "used_memmap": use_memmap,
        "weights": weights_info,
        "weights_out": weights_path_str,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Left-right arena mirror augmentation and wait/play class weight computation."
    )
    parser.add_argument(
        "--verify-flip-symmetry",
        action="store_true",
        help="run exact mirror symmetry verification checks and exit",
    )
    parser.add_argument("--input", type=Path, default=None, help="input .npz dataset path")
    parser.add_argument("--output", type=Path, default=None, help="output augmented .npz dataset path")
    parser.add_argument("--weights-out", type=Path, default=None, help="optional JSON path for class weights")
    parser.add_argument("--chunk-size", type=int, default=2048, help="rows per chunk for low-RAM processing")
    parser.add_argument("--uncompressed", action="store_true", help="write uncompressed .npz")
    args = parser.parse_args(argv)

    if args.verify_flip_symmetry:
        verify_flip_symmetry()
        print("verify_flip_symmetry: PASS")
        if args.input is None and args.output is None:
            return 0

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless only --verify-flip-symmetry is specified")

    summary = augment_npz_dataset(
        args.input,
        args.output,
        weights_out=args.weights_out,
        chunk_size=args.chunk_size,
        compressed=not args.uncompressed,
    )
    print(
        f"augmented {summary['input_samples']} -> {summary['output_samples']} samples "
        f"-> {summary['output_path']}"
    )
    if summary["weights"] is not None:
        print(f"class_weights={summary['weights']['class_weights']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
