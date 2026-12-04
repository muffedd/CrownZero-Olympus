"""Behavioral-cloning dataset: one .npz per match (see docs/DATA_FORMAT.md)."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from contracts.validators import DECK, G_HAND_IDS, SPELL_IDS
from ml.masks import NUM_CARD_CHOICES, WAIT_INDEX

SPATIAL_SHAPE = (56, 16, 12)
GLOBAL_DIM = 20
NUM_ZONES = 96
ZONE_ROWS, ZONE_COLS = 8, 12

# name -> (per-frame shape, dtype)
SCHEMA: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {
    "spatial": (SPATIAL_SHAPE, np.dtype(np.float32)),
    "global_vec": ((GLOBAL_DIM,), np.dtype(np.float32)),
    "card_label": ((), np.dtype(np.int64)),
    "zone_label": ((), np.dtype(np.int64)),
    "card_mask": ((NUM_CARD_CHOICES,), np.dtype(np.bool_)),
    "zone_mask": ((NUM_ZONES,), np.dtype(np.bool_)),
    "win_label": ((), np.dtype(np.float32)),
    "enemy_elixir": ((), np.dtype(np.float32)),
}


class DataFormatError(ValueError):
    pass


def card_zone_mask(zone_mask: np.ndarray, global_vec: np.ndarray) -> np.ndarray:
    """[T,96] troop placement mask + [T,20] globals -> [T,5,96] per-card zone mask.

    Same rule as serve/policy_server.legality: a hand slot holding a spell
    (global_vec[4..7]) may target all 96 zones; every other row uses zone_mask.
    """
    hand = np.rint(global_vec[:, G_HAND_IDS]).astype(np.int64)  # [T,4]
    out = np.repeat(zone_mask[:, None, :], NUM_CARD_CHOICES, axis=1)
    slot_rows = [i for i in range(NUM_CARD_CHOICES) if i != WAIT_INDEX]
    spell = np.isin(hand, list(SPELL_IDS))  # [T,4]
    out[:, slot_rows, :] |= spell[:, :, None]
    return out


def validate_npz(path: str | Path) -> Dict[str, np.ndarray]:
    """Load one match file and check every array. Raises DataFormatError naming file + array."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except Exception as e:  # noqa: BLE001
        raise DataFormatError(f"{path}: cannot read .npz ({e})") from e

    missing = [k for k in SCHEMA if k not in arrays]
    if missing:
        raise DataFormatError(f"{path}: missing arrays {missing}")

    T = arrays["card_label"].shape[0] if arrays["card_label"].ndim == 1 else None
    if T is None or T == 0:
        raise DataFormatError(f"{path}: card_label must be 1-D with T > 0, got shape {arrays['card_label'].shape}")
    for name, (shape, dtype) in SCHEMA.items():
        a = arrays[name]
        if a.dtype != dtype:
            raise DataFormatError(f"{path}: array '{name}' dtype {a.dtype}, expected {dtype}")
        if a.shape != (T, *shape):
            raise DataFormatError(f"{path}: array '{name}' shape {a.shape}, expected {(T, *shape)}")

    card, zone = arrays["card_label"], arrays["zone_label"]
    if card.min() < 0 or card.max() >= NUM_CARD_CHOICES:
        raise DataFormatError(f"{path}: array 'card_label' values must be in 0..{NUM_CARD_CHOICES - 1}")
    play = card != WAIT_INDEX
    if play.any() and (zone[play].min() < 0 or zone[play].max() >= NUM_ZONES):
        raise DataFormatError(f"{path}: array 'zone_label' values must be in 0..{NUM_ZONES - 1} on play frames")
    if not arrays["card_mask"][:, WAIT_INDEX].all():
        raise DataFormatError(f"{path}: array 'card_mask' must have wait (index {WAIT_INDEX}) legal on every frame")
    hand = arrays["global_vec"][:, G_HAND_IDS]
    if not np.isfinite(hand).all() or (hand != np.rint(hand)).any() or hand.min() < -1 or hand.max() >= len(DECK):
        raise DataFormatError(f"{path}: array 'global_vec' hand ids [4..7] must be integers in -1..{len(DECK) - 1}")
    zone_mask = card_zone_mask(arrays["zone_mask"], arrays["global_vec"])
    if not arrays["card_mask"][np.arange(T), card].all():
        bad = int(np.flatnonzero(~arrays["card_mask"][np.arange(T), card])[0])
        raise DataFormatError(f"{path}: array 'card_label' frame {bad} is illegal under card_mask")
    if play.any():
        idx = np.flatnonzero(play)
        ok = zone_mask[idx, card[idx], zone[idx]]
        if not ok.all():
            raise DataFormatError(f"{path}: array 'zone_label' frame {int(idx[~ok][0])} is illegal under zone_mask")
    for name in ("spatial", "global_vec", "win_label", "enemy_elixir"):
        if not np.isfinite(arrays[name]).all():
            raise DataFormatError(f"{path}: array '{name}' contains NaN/inf")
    out = {k: arrays[k] for k in SCHEMA}
    out["zone_mask"] = zone_mask  # [T,5,96]: per-card, spells unrestricted
    return out


def list_matches(data_dir: str | Path) -> List[Path]:
    return sorted(Path(data_dir).glob("*.npz"))


def split_matches(files: Sequence[Path], val_split: float, seed: int) -> Tuple[List[Path], List[Path]]:
    """Split by MATCH so frames of one match never land in both splits."""
    files = list(files)
    if len(files) < 2:
        raise ValueError(f"need at least 2 match files to split, found {len(files)}")
    rng = random.Random(seed)
    rng.shuffle(files)
    n_val = min(len(files) - 1, max(1, round(len(files) * val_split)))
    return sorted(files[n_val:]), sorted(files[:n_val])


class BCDataset(Dataset):
    """All frames of the given match files, held in memory as tensors.
    zone_mask is per card ([N,5,96], see card_zone_mask)."""

    def __init__(self, files: Sequence[Path]) -> None:
        if not files:
            raise ValueError("BCDataset needs at least one .npz file")
        parts = [validate_npz(f) for f in files]
        self.files = list(files)
        self.t = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in SCHEMA}

    def __len__(self) -> int:
        return self.t["card_label"].shape[0]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {k: v[i] for k, v in self.t.items()}


def make_synthetic(
    n_matches: int, T: int, seed: int, out_dir: str | Path = "data/synthetic", wait_frac: float = 0.85
) -> List[Path]:
    """Write n_matches valid fake .npz files. NOT game data: random tensors plus an
    artificial learnable signal so a training smoke test can show loss going down.
    The signal: on play frames, global_vec[19] encodes the slot and a 1.0 is drawn
    on the current frame's channel 42 at the zone's cell. Hand ids in global_vec[4..7]
    are real deck ids, so spell plays may land outside zone_mask (as in real data)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for mi in range(n_matches):
        spatial = (rng.random((T, *SPATIAL_SHAPE), dtype=np.float32) * 0.1).astype(np.float32)
        global_vec = rng.random((T, GLOBAL_DIM), dtype=np.float32)
        hand = rng.integers(0, len(DECK), (T, 4))
        global_vec[:, G_HAND_IDS] = hand
        play = rng.random(T) >= wait_frac
        card = np.where(play, rng.integers(1, NUM_CARD_CHOICES, T), WAIT_INDEX).astype(np.int64)
        zone = rng.integers(0, NUM_ZONES, T).astype(np.int64)
        zone[~play] = 0

        card_mask = rng.random((T, NUM_CARD_CHOICES)) < 0.6
        card_mask[:, WAIT_INDEX] = True
        card_mask[np.arange(T), card] = True
        zone_mask = rng.random((T, NUM_ZONES)) < 0.6
        slot_ids = hand[np.arange(T), np.clip(card - 1, 0, 3)]
        troop_play = play & ~np.isin(slot_ids, list(SPELL_IDS))
        zone_mask[troop_play, zone[troop_play]] = True  # spell targets need not be troop-legal

        idx = np.flatnonzero(play)
        rows = (zone[idx] // ZONE_COLS) * (SPATIAL_SHAPE[1] // ZONE_ROWS)
        cols = zone[idx] % ZONE_COLS
        spatial[idx, 42, rows, cols] = 1.0
        global_vec[:, 19] = 0.0
        global_vec[idx, 19] = card[idx] / (NUM_CARD_CHOICES - 1)

        win = np.full(T, float(rng.random() < 0.5), dtype=np.float32)
        enemy_elixir = rng.random(T, dtype=np.float32)
        p = out / f"synthetic_{seed:03d}_{mi:04d}.npz"
        np.savez_compressed(
            p, spatial=spatial, global_vec=global_vec, card_label=card, zone_label=zone,
            card_mask=card_mask, zone_mask=zone_mask, win_label=win, enemy_elixir=enemy_elixir,
        )
        paths.append(p)
    return paths
