"""Slice 4 sim-to-real calibration on live USB phone states.npz captures.

Loads a trained from-scratch .pt checkpoint and real observations recorded by
vision/state_extractor.py (states.npz), runs a short distillation / BC /
temporal-consistency calibration pass, and writes an atomic calibrated .pt.

Every minibatch is exactly doubled with its left-right mirror (RAD, Laskin et al.,
NeurIPS 2020): spatial columns flipped, princess-tower HP (13, 14) / (16, 17) swapped,
tile masks flipped and zone labels mapped 12*r + c -> 12*r + (11 - c). The frozen
teacher anchors BOTH the card and the zone distributions (anchor_kl).

Usage:
    python ml/finetune_live.py --checkpoint best.pt --data data/live_capture/ --out calibrated.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.league_model import (
    FRAME_STACK,
    SINGLE_FRAME_CHANNELS,
    TACTICAL_COLS,
    apply_legal_masks,
    build_model,
    infer_legal_card_mask,
    infer_legal_tile_mask,
)
from ml.train_ppo_league import _spell_mask_for_slots, kl_from_logits, mirror_batch


def atomic_save_state_dict(model: torch.nn.Module, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, dst)


def load_state_dict_file(path: str | Path) -> dict[str, torch.Tensor]:
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in blob and isinstance(blob[key], dict):
                return blob[key]
        return blob
    raise ValueError(f"Unsupported checkpoint format in {ckpt_path}")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _segment_episodes(global_vec: np.ndarray, timestamps: np.ndarray | None) -> np.ndarray:
    """Assign episode IDs by splitting on timestamp gaps > 5s or match clock resets."""
    n = int(global_vec.shape[0])
    ep_ids = np.zeros((n,), dtype=np.int64)
    cur = 0
    for i in range(1, n):
        clock_reset = float(global_vec[i, 1]) + 0.02 < float(global_vec[i - 1, 1])
        time_gap = False
        if timestamps is not None and len(timestamps) == n:
            time_gap = abs(float(timestamps[i]) - float(timestamps[i - 1])) > 5000.0
        if clock_reset or time_gap:
            cur += 1
        ep_ids[i] = cur
    return ep_ids


def _build_stacks(spatial: np.ndarray, ep_ids: np.ndarray, frame_stack: int) -> np.ndarray:
    if frame_stack <= 1 or spatial.shape[1] == SINGLE_FRAME_CHANNELS * frame_stack:
        return spatial.astype(np.float32, copy=False)
    n, c, h, w = spatial.shape
    out = np.empty((n, c * frame_stack, h, w), dtype=np.float32)
    for i in range(n):
        ep = ep_ids[i]
        frames = []
        for offset in range(frame_stack - 1, -1, -1):
            j = i - offset
            while j < i and (j < 0 or ep_ids[j] != ep):
                j += 1
            frames.append(spatial[max(0, j)])
        out[i] = np.concatenate(frames, axis=0)
    return out


def load_live_states(data_path: str | Path, frame_stack: int = FRAME_STACK) -> dict[str, np.ndarray]:
    """Load one or more vision/state_extractor.py states.npz files."""
    root = Path(data_path)
    if root.is_file():
        files = [root]
    elif root.is_dir():
        files = sorted(p for p in root.rglob("*.npz") if p.is_file())
    else:
        raise FileNotFoundError(f"Live data path not found: {root}")
    if not files:
        raise FileNotFoundError(f"No .npz state files found under {root}")

    sp_list, gv_list, cm_list, tm_list, ep_list = [], [], [], [], []
    card_list, zone_list = [], []
    has_actions = True
    ep_offset = 0

    for path in files:
        with np.load(path, allow_pickle=False) as npz:
            if "spatial_grid" not in npz.files or "global_vector" not in npz.files:
                continue
            sp = np.asarray(npz["spatial_grid"], dtype=np.float32)
            gv = np.asarray(npz["global_vector"], dtype=np.float32)
            n = int(sp.shape[0])
            if n == 0:
                continue

            if "episode_id" in npz.files:
                # Recorder-provided ids are authoritative: densify them (0..k-1) and offset so ids
                # from different files never collide, even when the match clock never drops.
                raw_eps = np.asarray(npz["episode_id"], dtype=np.int64).reshape(-1)
                if raw_eps.shape[0] != n:
                    raise ValueError(f"{path}: episode_id has {raw_eps.shape[0]} rows, expected {n}")
                _, dense = np.unique(raw_eps, return_inverse=True)
                local_eps = dense.reshape(-1).astype(np.int64) + ep_offset
            else:
                ts = np.asarray(npz["timestamps"]) if "timestamps" in npz.files else None
                local_eps = _segment_episodes(gv, ts) + ep_offset
            ep_offset = int(local_eps.max()) + 1
            stacked = _build_stacks(sp, local_eps, frame_stack)

            if "legal_card_mask" in npz.files:
                cm = np.asarray(npz["legal_card_mask"], dtype=np.uint8)
            else:
                cm = infer_legal_card_mask(torch.from_numpy(gv)).numpy().astype(np.uint8)

            if "legal_tile_mask" in npz.files:
                tm = np.asarray(npz["legal_tile_mask"], dtype=np.uint8)
            else:
                tm = infer_legal_tile_mask(torch.from_numpy(stacked)).numpy().astype(np.uint8)

            sp_list.append(stacked)
            gv_list.append(gv)
            cm_list.append(cm)
            tm_list.append(tm)
            ep_list.append(local_eps)

            if "action_card_slot" in npz.files:
                c_act = np.asarray(npz["action_card_slot"], dtype=np.int64).reshape(n)
                if "action_zone_idx" in npz.files:
                    z_act = np.asarray(npz["action_zone_idx"], dtype=np.int64).reshape(n)
                elif "action_zone_xy" in npz.files:
                    xy = np.asarray(npz["action_zone_xy"], dtype=np.int64)
                    z_act = (xy[:, 0] * TACTICAL_COLS + xy[:, 1]).reshape(n)
                else:
                    z_act = np.zeros((n,), dtype=np.int64)
                card_list.append(c_act)
                zone_list.append(np.clip(z_act, 0, 95))
            else:
                has_actions = False

    if not sp_list:
        raise ValueError(f"No valid states.npz observations found in {root}")

    pack: dict[str, np.ndarray] = {
        "spatial": np.concatenate(sp_list, axis=0),
        "global_vec": np.concatenate(gv_list, axis=0),
        "legal_card_mask": np.concatenate(cm_list, axis=0),
        "legal_tile_mask": np.concatenate(tm_list, axis=0),
        "episode_id": np.concatenate(ep_list, axis=0),
    }
    if has_actions and card_list:
        pack["action_card_slot"] = np.concatenate(card_list, axis=0)
        pack["action_zone_idx"] = np.concatenate(zone_list, axis=0)
    return pack


def _perturb_live_obs(
    spatial: torch.Tensor,
    global_vec: torch.Tensor,
    unit_drop_prob: float = 0.12,
    elixir_noise_std: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply mild realistic phone-vision dropout and elixir reading jitter."""
    sp_noisy = spatial.clone()
    bsz, channels, h, w = sp_noisy.shape
    num_frames = channels // SINGLE_FRAME_CHANNELS
    for f in range(num_frames):
        base = f * SINGLE_FRAME_CHANNELS
        keep = (torch.rand((bsz, 1, h, w), device=spatial.device) > unit_drop_prob).to(sp_noisy.dtype)
        sp_noisy[:, base : base + 12] = sp_noisy[:, base : base + 12] * keep

    gv_noisy = global_vec.clone()
    noise = torch.randn_like(gv_noisy[:, 0]) * elixir_noise_std
    gv_noisy[:, 0] = (gv_noisy[:, 0] + noise).clamp(0.0, 1.0)
    return sp_noisy, gv_noisy


def _derive_hp_win_anchor(global_vec: torch.Tensor) -> torch.Tensor:
    """Soft calibration anchor from remaining ally vs enemy tower HP fractions."""
    ally_hp = global_vec[:, 13:16].sum(dim=1)
    enemy_hp = global_vec[:, 16:19].sum(dim=1)
    diff = ally_hp - enemy_hp
    return torch.sigmoid(2.0 * diff)


class ResidualLogitAdapter(nn.Module):
    """Zero-initialized residual action adapter (ResFiT, arXiv:2509.19301).

    Wraps a frozen final ``nn.Linear`` or ``nn.Conv2d`` action head layer and learns
    an additive zero-initialized weight/bias delta that folds cleanly back into the
    base layer before checkpoint saving.
    """

    def __init__(self, base: nn.Linear | nn.Conv2d) -> None:
        super().__init__()
        if not isinstance(base, (nn.Linear, nn.Conv2d)):
            raise TypeError(f"ResidualLogitAdapter expects nn.Linear or nn.Conv2d, got {type(base).__name__}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.delta_weight = nn.Parameter(torch.zeros_like(base.weight))
        if base.bias is not None:
            self.delta_bias: nn.Parameter | None = nn.Parameter(torch.zeros_like(base.bias))
        else:
            self.register_parameter("delta_bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base.weight + self.delta_weight
        b = (self.base.bias + self.delta_bias) if (self.base.bias is not None and self.delta_bias is not None) else self.base.bias
        if isinstance(self.base, nn.Linear):
            return F.linear(x, w, b)
        return F.conv2d(
            x,
            w,
            b,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            groups=self.base.groups,
        )

    @torch.no_grad()
    def fold_into_base(self) -> nn.Linear | nn.Conv2d:
        """Merge the learned residual delta into the base layer and return it."""
        self.base.weight.add_(self.delta_weight)
        if self.base.bias is not None and self.delta_bias is not None:
            self.base.bias.add_(self.delta_bias)
        return self.base


def attach_residual_adapters(model: nn.Module) -> list[ResidualLogitAdapter]:
    """Freeze all base weights and attach zero-init residual adapters to action heads."""
    for p in model.parameters():
        p.requires_grad_(False)
    adapters: list[ResidualLogitAdapter] = []
    for head_name in ("card_head", "zone_decoder", "zone_head"):
        head = getattr(model, head_name, None)
        if isinstance(head, nn.Sequential) and len(head) > 0 and isinstance(head[-1], (nn.Linear, nn.Conv2d)):
            adapter = ResidualLogitAdapter(head[-1])
            head[-1] = adapter
            adapters.append(adapter)
    if not adapters:
        raise ValueError("No compatible action head layers found for ResidualLogitAdapter.")
    return adapters


def fold_residual_adapters(model: nn.Module) -> int:
    """Fold all attached ResidualLogitAdapter layers back into standard base layers."""
    folded = 0
    for head_name in ("card_head", "zone_decoder", "zone_head"):
        head = getattr(model, head_name, None)
        if isinstance(head, nn.Sequential) and len(head) > 0 and isinstance(head[-1], ResidualLogitAdapter):
            head[-1] = head[-1].fold_into_base()
            folded += 1
    return folded


def finetune_live(
    checkpoint_path: str | Path,
    data_path: str | Path,
    out_path: str | Path,
    variant: str = "final",
    frame_stack: int = FRAME_STACK,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-4,
    anchor_kl: float = 0.5,
    temp_consistency_coef: float = 0.2,
    device_name: str | None = None,
    seed: int = 42,
    mirror_aug: bool = True,
    residual_adapter: bool = False,
) -> dict[str, Any]:
    """Run sim-to-real calibration on live phone states.npz and save calibrated .pt."""
    _set_seed(seed)
    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    data = load_live_states(data_path, frame_stack=frame_stack)
    n_samples = int(data["spatial"].shape[0])
    has_actions = "action_card_slot" in data

    model = build_model(variant=variant).to(device)
    state = load_state_dict_file(checkpoint_path)
    model.load_state_dict(state, strict=True)

    teacher = copy.deepcopy(model).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    if residual_adapter:
        attach_residual_adapters(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    sp_all = torch.from_numpy(data["spatial"]).to(device)
    gv_all = torch.from_numpy(data["global_vec"]).to(device)
    cm_all = torch.from_numpy(data["legal_card_mask"].astype(np.bool_)).to(device)
    tm_all = torch.from_numpy(data["legal_tile_mask"].astype(np.bool_)).to(device)
    ep_all = data["episode_id"]

    card_all = torch.from_numpy(data["action_card_slot"]).to(device) if has_actions else None
    zone_all = torch.from_numpy(data["action_zone_idx"]).to(device) if has_actions else None

    # Pre-index valid consecutive pairs (t, t+1) within the same episode for temporal smoothness.
    pair_indices = [i for i in range(n_samples - 1) if ep_all[i] == ep_all[i + 1]]
    pair_tensor = torch.tensor(pair_indices, dtype=torch.long, device=device) if pair_indices else None

    epoch_losses: list[float] = []
    bs = max(1, min(batch_size, n_samples))

    for _epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        batch_losses = []

        for start in range(0, n_samples, bs):
            idx = perm[start : start + bs]
            sp_b = sp_all[idx]
            gv_b = gv_all[idx]
            cm_b = cm_all[idx]
            tm_b = tm_all[idx]
            c_y = card_all[idx] if (has_actions and card_all is not None) else None
            z_y = zone_all[idx] if (has_actions and zone_all is not None) else None

            if mirror_aug:
                # Exact 2x batch: originals + their left-right mirrors (card labels are invariant).
                sp_m, gv_m, cm_m, tm_m, z_m = mirror_batch(sp_b, gv_b, cm_b, tm_b, z_y)
                sp_b = torch.cat([sp_b, sp_m], dim=0)
                gv_b = torch.cat([gv_b, gv_m], dim=0)
                cm_b = torch.cat([cm_b, cm_m], dim=0)
                tm_b = torch.cat([tm_b, tm_m], dim=0)
                if c_y is not None and z_y is not None and z_m is not None:
                    c_y = torch.cat([c_y, c_y], dim=0)
                    z_y = torch.cat([z_y, z_m], dim=0)
            n_b = sp_b.shape[0]

            sp_noisy, gv_noisy = _perturb_live_obs(sp_b, gv_b)

            if c_y is not None and z_y is not None:
                safe_cm = cm_b.clone()
                safe_cm[torch.arange(n_b, device=device), c_y] = True
                spell_mask = _spell_mask_for_slots(gv_b, c_y)
                with torch.no_grad():
                    t_out = teacher(sp_b, gv_b, card_choice=c_y)
                    t_card_m, t_zone_m = apply_legal_masks(
                        t_out["card_logits"],
                        t_out["zone_logits"],
                        legal_card_mask=safe_cm,
                        legal_tile_mask=tm_b,
                        is_spell_mask=spell_mask,
                    )
                s_out = model(sp_noisy, gv_noisy, card_choice=c_y)
                s_card_m, s_zone_m = apply_legal_masks(
                    s_out["card_logits"],
                    s_out["zone_logits"],
                    legal_card_mask=safe_cm,
                    legal_tile_mask=tm_b,
                    is_spell_mask=spell_mask,
                )
                loss = F.cross_entropy(s_card_m, c_y)
                play_mask = c_y > 0
                if bool(play_mask.any()):
                    loss = loss + F.cross_entropy(s_zone_m[play_mask], z_y[play_mask])
                if anchor_kl > 0.0:
                    # Teacher anchor KL(teacher || student) on BOTH card and (played) zone heads.
                    kl_card = kl_from_logits(t_card_m, s_card_m).mean()
                    loss = loss + anchor_kl * kl_card
                    if bool(play_mask.any()):
                        kl_zone = kl_from_logits(t_zone_m[play_mask], s_zone_m[play_mask]).mean()
                        loss = loss + anchor_kl * kl_zone
            else:
                with torch.no_grad():
                    t_out = teacher(sp_b, gv_b)
                    t_card_m, t_zone_m = apply_legal_masks(
                        t_out["card_logits"],
                        t_out["zone_logits"],
                        legal_card_mask=cm_b,
                        legal_tile_mask=tm_b,
                    )
                s_out = model(sp_noisy, gv_noisy)
                s_card_m, s_zone_m = apply_legal_masks(
                    s_out["card_logits"],
                    s_out["zone_logits"],
                    legal_card_mask=cm_b,
                    legal_tile_mask=tm_b,
                )
                kl_card = kl_from_logits(t_card_m, s_card_m).mean()
                kl_zone = kl_from_logits(t_zone_m, s_zone_m).mean()
                win_anchor = _derive_hp_win_anchor(gv_b)
                win_cal = F.binary_cross_entropy_with_logits(s_out["win_logit"].squeeze(-1), win_anchor)
                loss = anchor_kl * (kl_card + 0.5 * kl_zone) + 0.25 * win_cal

            # Temporal consistency on consecutive real phone frames (0.5s apart).
            if pair_tensor is not None and temp_consistency_coef > 0.0:
                k_pairs = min(int(pair_tensor.shape[0]), bs)
                sel = torch.randperm(int(pair_tensor.shape[0]), device=device)[:k_pairs]
                p0 = pair_tensor[sel]
                p1 = p0 + 1
                o0 = model(sp_all[p0], gv_all[p0])
                o1 = model(sp_all[p1], gv_all[p1])
                win_diff = F.mse_loss(torch.sigmoid(o0["win_logit"]), torch.sigmoid(o1["win_logit"]))
                ex_diff = F.smooth_l1_loss(o0["enemy_elixir"], o1["enemy_elixir"])
                loss = loss + temp_consistency_coef * (win_diff + 0.05 * ex_diff)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            batch_losses.append(float(loss.detach().item()))

        epoch_losses.append(float(np.mean(batch_losses)) if batch_losses else 0.0)

    if residual_adapter:
        fold_residual_adapters(model)

    out_target = Path(out_path)
    if out_target.suffix.lower() != ".pt":
        out_target.mkdir(parents=True, exist_ok=True)
        ckpt_dst = out_target / "calibrated.pt"
    else:
        ckpt_dst = out_target

    atomic_save_state_dict(model, ckpt_dst)

    summary = {
        "input_checkpoint": str(Path(checkpoint_path)),
        "output_checkpoint": str(ckpt_dst),
        "samples": n_samples,
        "mode": "supervised_bc_plus_kl" if has_actions else "self_distillation_calibration",
        "mirror_aug": bool(mirror_aug),
        "residual_adapter": bool(residual_adapter),
        "epochs": epochs,
        "start_loss": epoch_losses[0] if epoch_losses else 0.0,
        "end_loss": epoch_losses[-1] if epoch_losses else 0.0,
    }
    report_path = ckpt_dst.with_suffix(".calibration.json")
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Slice 4 live USB phone sim-to-real calibration.")
    parser.add_argument("--checkpoint", required=True, help="Trained local .pt checkpoint to calibrate.")
    parser.add_argument("--data", required=True, help="Path to states.npz or directory of live captures.")
    parser.add_argument("--out", required=True, help="Output calibrated .pt path or directory.")
    parser.add_argument("--variant", default="final", help="Model architecture variant.")
    parser.add_argument("--frame-stack", type=int, default=FRAME_STACK, help="Number of stacked spatial frames.")
    parser.add_argument("--epochs", type=int, default=8, help="Calibration epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Minibatch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Calibration learning rate.")
    parser.add_argument("--anchor-kl", type=float, default=0.5, help="Teacher KL regularization strength.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable exact 2x left-right mirrored batches.")
    parser.add_argument(
        "--residual-adapter",
        action="store_true",
        help="ResFiT mode: freeze base weights and train zero-init residual action adapters, then fold into .pt.",
    )
    parser.add_argument("--device", default=None, help="Device override (cpu or cuda).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = finetune_live(
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        out_path=args.out,
        variant=args.variant,
        frame_stack=args.frame_stack,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        anchor_kl=args.anchor_kl,
        device_name=args.device,
        seed=args.seed,
        mirror_aug=not args.no_mirror,
        residual_adapter=bool(args.residual_adapter),
    )
    print(
        f"[finetune_live] mode={summary['mode']} samples={summary['samples']} "
        f"start_loss={summary['start_loss']:.4f} end_loss={summary['end_loss']:.4f} "
        f"out={summary['output_checkpoint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
