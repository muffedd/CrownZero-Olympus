"""Blank-weight Curriculum PPO + Multi-Agent League Self-Play trainer.

CLI compatible with ml/colab/ablation_worker.ipynb:
    python ml/train_ppo_league.py --config <yaml> --out <dir>

Frontier RL upgrades (all YAML-configurable, defaults in brackets):
    - SPO policy loss (Xie et al., ICML 2024) [policy_loss_type: spo]; DAPO clip-higher +
      dual-clip (Ye et al., AAAI 2020) [dual_clip]; vanilla PPO clip [clip].
    - Forced-wait masking: policy gradient + card entropy only on ticks with a real choice;
      decoupled card / zone entropy [zone_entropy_weight: 0.15] (KataCR 2024).
    - Per-minibatch advantage normalisation, approx-KL early stop [target_kl: 0.02],
      linear LR (-> 0.1x) and entropy (-> 0.25x) annealing.
    - HL-Gauss dual-gamma critics [gamma_short: 0.95, gamma_long: 0.995, adv 0.3/0.7 blend],
      falling back to Huber on a scalar value head.
    - RAD / DrAC left-right equivariant mirror regularisation [mirror_coef: 0.1] (Laskin et al., 2020).
    - BC warm start: critic warmup [critic_warmup_updates: 10, auto-scaled] + annealed kickstarting
      KL-to-BC [kickstart_coef: 0.25 -> 0 over 40% of updates] (Vinyals et al., 2019; Schmitt et al., 2018).
    - NashPG moving magnet KL in Stage 3 [magnet_kl_coef: 0.05, magnet_tau: 0.005].
    - Live PFSP league: 55% latest self / 30% PFSP (1 - x)^2 / 15% scripted, opponents swapped only
      at episode boundaries.
    - AdamW(betas=(0.9, 0.99), eps=1e-5) + L2-Init regenerative regularisation [l2_init_coef: 1e-4].
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import random
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.league_model import (
    FRAME_STACK,
    NUM_ZONES,
    SINGLE_FRAME_CHANNELS,
    TACTICAL_COLS,
    ClashRoyaleNet,
    apply_legal_masks,
    build_model,
    infer_legal_card_mask,
    infer_legal_tile_mask,
    is_card_spell,
)


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module if wrapped by torch.compile."""
    return getattr(model, "_orig_mod", model)


def atomic_save_state_dict(model: torch.nn.Module, dst: Path) -> None:
    """Atomically write a pure model state_dict (.pt)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(_unwrap_model(model).state_dict(), tmp)
    os.replace(tmp, dst)


def load_local_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a local from-scratch checkpoint state_dict."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in blob and isinstance(blob[key], dict):
                return blob[key]
        return blob
    raise ValueError(f"Unsupported checkpoint payload in {ckpt_path}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, dict) else {}


def _make_scripted_opponent(kind: str, seed: int = 0) -> Any:
    """Lazily construct a scripted benchmark opponent from sim.league_opponents."""
    from sim.league_opponents import (
        BridgeSpamBot,
        HeavyBeatdownBot,
        PassiveBot,
        RandomBot,
    )

    key = kind.strip().lower()
    if key == "passive":
        return PassiveBot()
    if key in {"aggro", "fast", "rush"}:
        return BridgeSpamBot()
    if key in {"heavy", "tank"}:
        return HeavyBeatdownBot()
    if key == "random":
        return RandomBot(seed=seed)
    return PassiveBot()


class PolicyOpponent:
    """Adapter exposing a ClashRoyaleNet as a simulator opponent with .act(obs)."""

    def __init__(
        self,
        model: ClashRoyaleNet,
        frame_stack: int = FRAME_STACK,
        deterministic: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.frame_stack = max(1, int(frame_stack))
        self.deterministic = deterministic
        self.device = torch.device(device)
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_time: float = -1.0

    def reset(self) -> None:
        self._frames.clear()
        self._last_time = -1.0
        self.model.reset_hidden()

    @torch.inference_mode()
    def act(self, obs: dict[str, np.ndarray]) -> dict[str, Any]:
        spatial = np.asarray(obs["spatial_grid"], dtype=np.float32)
        gvec = np.asarray(obs["global_vector"], dtype=np.float32)
        cur_time = float(gvec[1])
        if not self._frames or cur_time + 1e-4 < self._last_time:
            self._frames.clear()
            for _ in range(self.frame_stack):
                self._frames.append(spatial.copy())
            self.model.reset_hidden()
        else:
            self._frames.append(spatial.copy())
        self._last_time = cur_time

        stacked = (
            np.concatenate(list(self._frames), axis=0)
            if self.frame_stack > 1
            else spatial
        )
        wrapped_obs = {
            "spatial_grid": stacked,
            "global_vector": gvec,
            "legal_card_mask": obs.get("legal_card_mask"),
            "legal_tile_mask": obs.get("legal_tile_mask"),
        }
        if wrapped_obs["legal_card_mask"] is None:
            wrapped_obs.pop("legal_card_mask")
        if wrapped_obs["legal_tile_mask"] is None:
            wrapped_obs.pop("legal_tile_mask")

        res = self.model.select_action(wrapped_obs, deterministic=self.deterministic)
        return {
            "action_card_slot": int(res["action_card_slot"]),
            "action_zone_xy": [int(res["action_zone_xy"][0]), int(res["action_zone_xy"][1])],
        }


class FrameStackManager:
    """Maintains per-environment spatial frame stacks [N, 14*K, 16, 12]."""

    def __init__(self, num_envs: int, frame_stack: int = FRAME_STACK) -> None:
        self.num_envs = int(num_envs)
        self.frame_stack = max(1, int(frame_stack))
        self._buf = np.zeros(
            (self.num_envs, self.frame_stack, SINGLE_FRAME_CHANNELS, 16, 12),
            dtype=np.float32,
        )

    def reset_all(self, spatial_batch: np.ndarray) -> np.ndarray:
        for k in range(self.frame_stack):
            self._buf[:, k] = spatial_batch
        return self.current()

    def step_update(self, spatial_batch: np.ndarray, done_mask: np.ndarray) -> np.ndarray:
        self.step_update_inplace(spatial_batch, done_mask)
        return self.current()

    def step_update_inplace(self, spatial_batch: np.ndarray, done_mask: np.ndarray) -> np.ndarray:
        if self.frame_stack > 1:
            self._buf[:, :-1] = self._buf[:, 1:]
        self._buf[:, -1] = spatial_batch
        if np.any(done_mask):
            self._buf[done_mask] = spatial_batch[done_mask, None]
        return self.current_view()

    def current_view(self) -> np.ndarray:
        if self.frame_stack == 1:
            return self._buf[:, 0]
        return self._buf.reshape(self.num_envs, self.frame_stack * SINGLE_FRAME_CHANNELS, 16, 12)

    def current(self) -> np.ndarray:
        return self.current_view().copy()



# ---------------------------------------------------------------------------
# GPU-friendly spell lookup (replaces the per-row .cpu().tolist() Python loop).
# ---------------------------------------------------------------------------

_SPELL_LUT_SIZE = 256
_SPELL_LUT_CPU: torch.Tensor | None = None
_SPELL_LUT_BY_DEVICE: dict[str, torch.Tensor] = {}


def _spell_lookup(device: torch.device | str) -> torch.Tensor:
    """Precomputed boolean ``[256]`` card-id -> is_spell lookup tensor cached per device."""
    global _SPELL_LUT_CPU
    key = str(torch.device(device))
    lut = _SPELL_LUT_BY_DEVICE.get(key)
    if lut is None:
        if _SPELL_LUT_CPU is None:
            _SPELL_LUT_CPU = torch.tensor(
                [bool(is_card_spell(cid)) for cid in range(_SPELL_LUT_SIZE)], dtype=torch.bool
            )
        lut = _SPELL_LUT_CPU.to(device)
        _SPELL_LUT_BY_DEVICE[key] = lut
    return lut


def _spell_mask_for_slots(global_batch: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """[B] bool: does the chosen slot (1..4) hold a spell card? Fully vectorised, no host sync."""
    lut = _spell_lookup(global_batch.device)
    hand_ids = torch.round(global_batch[:, 4:8]).to(torch.long)  # [B, 4]
    slot = slots.to(device=global_batch.device, dtype=torch.long).reshape(-1)
    is_hand_slot = (slot >= 1) & (slot <= 4)
    col = (slot - 1).clamp(0, 3).unsqueeze(1)
    card_id = hand_ids.gather(1, col).squeeze(1)
    valid = is_hand_slot & (card_id >= 0) & (card_id < _SPELL_LUT_SIZE)
    return lut[card_id.clamp(0, _SPELL_LUT_SIZE - 1)] & valid


# ---------------------------------------------------------------------------
# RAD / DrAC left-right equivariant mirroring (Laskin et al., NeurIPS 2020; Raileanu et al., 2021).
# ---------------------------------------------------------------------------

# global_vector princess-tower HP slots: ally (13 left, 14 right), enemy (16 left, 17 right).
MIRROR_GLOBAL_SWAPS: tuple[tuple[int, int], ...] = ((13, 14), (16, 17))
_MIRROR_PERM_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _mirror_global_perm(dim: int, device: torch.device | str) -> torch.Tensor:
    key = (dim, str(torch.device(device)))
    cached = _MIRROR_PERM_CACHE.get(key)
    if cached is not None:
        return cached
    perm = list(range(dim))
    for a, b in MIRROR_GLOBAL_SWAPS:
        if a < dim and b < dim:
            perm[a], perm[b] = perm[b], perm[a]
    t = torch.as_tensor(perm, dtype=torch.long, device=device)
    _MIRROR_PERM_CACHE[key] = t
    return t


def mirror_zone_index(zone_act: torch.Tensor) -> torch.Tensor:
    """Map tactical zone index ``12*r + c -> 12*r + (11 - c)``."""
    z = zone_act.to(torch.long)
    row = torch.div(z, TACTICAL_COLS, rounding_mode="floor")
    col = z - row * TACTICAL_COLS
    return row * TACTICAL_COLS + (TACTICAL_COLS - 1 - col)


def mirror_zone_logits(zone_logits: torch.Tensor) -> torch.Tensor:
    """Mirror ``[B, 96]`` zone logits / probabilities left-right on the 8x12 tactical grid."""
    shape = zone_logits.shape
    return zone_logits.reshape(*shape[:-1], NUM_ZONES // TACTICAL_COLS, TACTICAL_COLS).flip(-1).reshape(shape)


def mirror_batch(
    spatial: torch.Tensor,
    glob: torch.Tensor,
    card_mask: torch.Tensor | None,
    tile_mask: torch.Tensor | None,
    zone_act: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Left-right mirror an observation/action batch.

    - ``spatial [B, C, 16, 12]`` flipped along the column axis (dim=-1).
    - ``glob [B, 20]`` with left/right princess tower HP swapped: (13, 14) and (16, 17).
    - ``card_mask`` is invariant (hand cards do not move).
    - ``tile_mask [B, 8, 12]`` (or flat ``[B, 96]``) flipped along columns.
    - ``zone_act`` mapped ``12*r + c -> 12*r + (11 - c)``.
    """
    sp_m = spatial.flip(-1)
    g_m = glob.index_select(-1, _mirror_global_perm(glob.shape[-1], glob.device))
    tm_m: torch.Tensor | None = None
    if tile_mask is not None:
        if tile_mask.shape[-1] == NUM_ZONES:
            tm_m = mirror_zone_logits(tile_mask)
        else:
            tm_m = tile_mask.flip(-1)
    z_m = mirror_zone_index(zone_act) if zone_act is not None else None
    return sp_m, g_m, card_mask, tm_m, z_m


# ---------------------------------------------------------------------------
# Losses: SPO / dual-clip / clip surrogates, masked KL, HL-Gauss critics, L2-Init.
# ---------------------------------------------------------------------------

POLICY_LOSS_TYPES = ("spo", "cispo", "dual_clip", "clip")


def policy_loss_per_sample(
    ratio: torch.Tensor,
    adv: torch.Tensor,
    clip_eps: float,
    loss_type: str = "spo",
    clip_eps_high: float = 0.28,
    dual_clip_c: float = 3.0,
) -> torch.Tensor:
    """Per-sample policy loss (to be minimised).

    - ``spo`` (Xie et al., ICML 2024 Simple Policy Optimization):
      ``-(r*A - |A| / (2*eps) * (r - 1)^2)``.
    - ``cispo`` (MiniMax-M1 2025 + DAPO asymmetric clip-higher ``[1 - eps, 1 + eps_high]``):
      ``-(sg(clip(r, 1 - eps, 1 + eps_high)) * A * log(r))``, preserving exact advantage sign
      on every sample without SPO's sign-flip when ``r > 1 + eps``.
    - ``dual_clip`` (DAPO clip-higher ``[1 - eps, 1 + 0.28]`` + Ye et al. AAAI 2020 dual clip):
      for ``A < 0`` the objective is floored at ``c * A`` with ``c = 3``.
    - ``clip``: vanilla PPO clipped surrogate.
    """
    kind = str(loss_type).strip().lower()
    if kind == "spo":
        return -(ratio * adv - (adv.abs() / (2.0 * clip_eps)) * (ratio - 1.0) ** 2)
    if kind == "cispo":
        is_weight = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps_high).detach()
        return -(is_weight * adv * torch.log(ratio.clamp_min(1e-8)))
    if kind == "dual_clip":
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps_high)
        obj = torch.min(ratio * adv, clipped * adv)
        obj = torch.where(adv < 0, torch.max(obj, dual_clip_c * adv), obj)
        return -obj
    if kind in {"clip", "ppo"}:
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        return -torch.min(ratio * adv, clipped * adv)
    raise ValueError(f"Unknown policy_loss_type {loss_type!r}; expected one of {POLICY_LOSS_TYPES}")


class CardQHead(torch.nn.Module):
    """Training-only prefix critic Q(s, a_card) for PACT factored (card -> zone) advantages.

    Never stored in ClashRoyaleNet.state_dict(), so deployment checkpoints stay unchanged.
    """

    def __init__(self, hidden_dim: int, num_card_choices: int = 5) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, num_card_choices),
        )

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.net(ctx)


@torch.no_grad()
def apply_oomd_(
    model: torch.nn.Module,
    prev_grads: list[torch.Tensor | None],
    oomd_coef: float,
) -> None:
    """Optimistic Online Mirror Descent gradient step: ``g <- g + c * (g - g_prev)`` (Cai et al., NeurIPS 2024)."""
    if oomd_coef <= 0.0:
        return
    params = list(model.parameters())
    if len(prev_grads) != len(params):
        prev_grads.clear()
        prev_grads.extend([None] * len(params))
    for i, p in enumerate(params):
        if p.grad is None:
            continue
        g_cur = p.grad.detach().clone()
        g_prev = prev_grads[i]
        if g_prev is not None and g_prev.shape == g_cur.shape:
            p.grad.add_(g_cur - g_prev, alpha=oomd_coef)
        prev_grads[i] = g_cur


def kl_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Row-wise ``KL(softmax(p) || softmax(q))`` that stays finite on -1e9 legal-masked logits."""
    log_p = F.log_softmax(p_logits, dim=-1).clamp_min(-60.0)
    log_q = F.log_softmax(q_logits, dim=-1).clamp_min(-60.0)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


def _masked_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    w = weights.to(values.dtype)
    return (values * w).sum() / w.sum().clamp_min(1.0)


def _local_hl_gauss_ce(logits: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """Fallback HL-Gauss symlog cross-entropy when the critic module exposes no ``.loss``."""
    k = logits.shape[-1]
    edges = torch.linspace(-5.0, 5.0, k + 1, dtype=logits.dtype, device=logits.device)
    sigma = 0.75 * 10.0 / k
    t = torch.sign(returns) * torch.log1p(returns.abs())
    t = t.to(logits.dtype).clamp(-5.0, 5.0).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges - t) / (sigma * math.sqrt(2.0))))
    target = (cdf[..., 1:] - cdf[..., :-1]) / (cdf[..., -1:] - cdf[..., :1]).clamp_min(1e-8)
    return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def _hl_gauss_ce(model: torch.nn.Module, logits: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    head = getattr(model, "value_head", None)
    loss_fn = getattr(head, "loss", None)
    if callable(loss_fn):
        return loss_fn(logits, returns)
    return _local_hl_gauss_ce(logits, returns)


def value_loss(
    model: torch.nn.Module,
    out: dict[str, torch.Tensor],
    returns_short: torch.Tensor,
    returns_long: torch.Tensor,
    returns_blend: torch.Tensor,
) -> torch.Tensor:
    """HL-Gauss dual-gamma cross-entropy if categorical critics exist, else Huber on scalar value."""
    if "value_short_logits" in out and "value_long_logits" in out:
        return _hl_gauss_ce(model, out["value_short_logits"], returns_short) + _hl_gauss_ce(
            model, out["value_long_logits"], returns_long
        )
    return F.smooth_l1_loss(out["value"].reshape(-1), returns_blend.reshape(-1))


def _critic_outputs(model: ClashRoyaleNet, ctx: torch.Tensor) -> dict[str, torch.Tensor]:
    """Critic outputs from the shared context (dual HL-Gauss if available, else scalar)."""
    head = model.value_head
    if hasattr(head, "logits") and hasattr(head, "decode"):
        short_logits, long_logits = head.logits(ctx)
        v_short, v_long, value = head.decode(short_logits, long_logits)
        return {
            "value_short_logits": short_logits,
            "value_long_logits": long_logits,
            "value_short": v_short.reshape(-1),
            "value_long": v_long.reshape(-1),
            "value": value.reshape(-1),
        }
    value = head(ctx).reshape(-1)
    return {"value": value, "value_short": value, "value_long": value}


def l2_init_penalty(model: torch.nn.Module, theta0: list[torch.Tensor]) -> torch.Tensor:
    """Regenerative L2-Init regulariser ``sum ||theta - theta_0||^2`` (Kumar et al., 2023)."""
    total: torch.Tensor | None = None
    for p, p0 in zip(model.parameters(), theta0):
        if not p.requires_grad:
            continue
        term = (p - p0).pow(2).sum()
        total = term if total is None else total + term
    if total is None:
        return torch.zeros((), device=next(model.parameters()).device)
    return total


def snapshot_params(model: torch.nn.Module) -> list[torch.Tensor]:
    """Detached clone of the parameters (theta_0 for L2-Init)."""
    return [p.detach().clone() for p in model.parameters()]


@torch.no_grad()
def ema_update_(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    """In-place Polyak update ``target <- (1 - tau) * target + tau * source`` (NashPG moving magnet)."""
    for pt, ps in zip(target.parameters(), source.parameters()):
        pt.mul_(1.0 - tau).add_(ps.detach(), alpha=tau)
    for bt, bs in zip(target.buffers(), source.buffers()):
        bt.copy_(bs)


def make_frozen_copy(model: torch.nn.Module) -> torch.nn.Module:
    clone = copy.deepcopy(model).eval()
    for p in clone.parameters():
        p.requires_grad_(False)
    return clone


class RunningRewardScaler:
    """Running unit-variance reward scaling (SimBaV2, arXiv:2502.15280).

    Welford/Chan running mean+variance over every reward seen; ``scale(r) = clip(r / max(std, 1e-3), +-10)``.
    Rewards are *not* mean-shifted (only divided by the std) so their sign/ordering is preserved.
    """

    def __init__(self, clip: float = 10.0, min_std: float = 1e-3) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.clip = float(clip)
        self.min_std = float(min_std)

    @property
    def std(self) -> float:
        return float(np.sqrt(self.m2 / self.count)) if self.count > 1 else 1.0

    def update(self, rewards: np.ndarray | float) -> None:
        x = np.asarray(rewards, dtype=np.float64).reshape(-1)
        n_b = x.size
        if n_b == 0:
            return
        mean_b = float(x.mean())
        m2_b = float(((x - mean_b) ** 2).sum())
        n_a = self.count
        tot = n_a + n_b
        delta = mean_b - self.mean
        self.mean += delta * n_b / tot
        self.m2 += m2_b + delta * delta * n_a * n_b / tot
        self.count = tot

    def scale(self, rewards: np.ndarray) -> np.ndarray:
        denom = max(self.std, self.min_std)
        return np.clip(np.asarray(rewards, dtype=np.float32) / denom, -self.clip, self.clip).astype(np.float32)

    def __call__(self, rewards: np.ndarray) -> np.ndarray:
        """Update statistics with ``rewards`` then return the scaled copy."""
        self.update(rewards)
        return self.scale(rewards)


def repo_adjust_advantages(
    adv: torch.Tensor,
    old_logp: torch.Tensor,
    repo_coef: float,
    select: torch.Tensor | None = None,
) -> torch.Tensor:
    """REPO-R entropy-preserving advantage (Petrenko et al., ICLR 2026, arXiv:2603.11682).

    ``adv' = adv - c * |adv| * clamp(old_logp, -10, 0) / 10`` then re-normalised over ``select`` samples.
    Low-probability (very negative log-prob) actions get a larger advantage bump, preserving entropy.
    """
    if repo_coef <= 0.0:
        return adv
    adj = adv - repo_coef * adv.abs() * old_logp.detach().clamp(-10.0, 0.0) / 10.0
    if select is None:
        select = torch.ones_like(adj, dtype=torch.bool)
    if int(select.sum().item()) > 1:
        ref = adj[select]
        adj = (adj - ref.mean()) / (ref.std(unbiased=False) + 1e-8)
    return adj


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE(gamma, lambda) over ``[T, N]`` buffers. Returns ``(advantages, returns)``."""
    steps = rewards.shape[0]
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros(rewards.shape[1:], dtype=np.float32)
    for t in range(steps - 1, -1, -1):
        non_terminal = 1.0 - dones[t]
        next_v = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


# ---------------------------------------------------------------------------
# Factored action sampling / evaluation.
# ---------------------------------------------------------------------------


def _sample_factored_actions(
    model: ClashRoyaleNet,
    spatial: torch.Tensor,
    global_vec: torch.Tensor,
    card_mask: torch.Tensor,
    tile_mask: torch.Tensor,
    use_legal_masks: bool = True,
    deterministic: bool = False,
) -> dict[str, torch.Tensor]:
    """Sample factored (card_slot, zone_idx) actions with exact log-probs and values."""
    encoded = model.encode(spatial, global_vec)
    ctx = encoded["ctx"]
    raw_card = encoded["card_logits"]
    assert ctx is not None and raw_card is not None

    if use_legal_masks:
        dummy_z = raw_card.new_zeros((raw_card.shape[0], NUM_ZONES))
        card_logits, _ = apply_legal_masks(raw_card, dummy_z, legal_card_mask=card_mask)
    else:
        card_logits = raw_card

    card_dist = torch.distributions.Categorical(logits=card_logits)
    if deterministic:
        card_action = torch.argmax(card_logits, dim=-1)
    else:
        card_action = card_dist.sample()
    card_logp = card_dist.log_prob(card_action)

    raw_zone = model.decode_zone_logits(encoded, card_choice=card_action)
    if use_legal_masks:
        spell_mask = _spell_mask_for_slots(global_vec, card_action)
        _, zone_logits = apply_legal_masks(
            card_logits,
            raw_zone,
            legal_tile_mask=tile_mask,
            is_spell_mask=spell_mask,
        )
    else:
        zone_logits = raw_zone

    zone_dist = torch.distributions.Categorical(logits=zone_logits)
    if deterministic:
        zone_action = torch.argmax(zone_logits, dim=-1)
    else:
        zone_action = zone_dist.sample()
    zone_logp = zone_dist.log_prob(zone_action)

    is_play = (card_action > 0).to(card_logp.dtype)
    joint_logp = card_logp + is_play * zone_logp
    critic = _critic_outputs(model, ctx)

    return {
        "card_action": card_action,
        "zone_action": zone_action,
        "logp": joint_logp,
        "card_logp": card_logp,
        "zone_logp": zone_logp,
        "value": critic["value"],
        "value_short": critic["value_short"],
        "value_long": critic["value_long"],
    }


def _masked_policy_logits(
    model: torch.nn.Module,
    spatial: torch.Tensor,
    global_vec: torch.Tensor,
    card_mask: torch.Tensor,
    tile_mask: torch.Tensor,
    card_action: torch.Tensor,
    use_legal_masks: bool,
    spell_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Forward pass returning legal-masked card logits, card-conditioned zone logits and raw outputs."""
    out = model(spatial, global_vec, card_choice=card_action)
    card_logits = out["card_logits"]
    zone_logits = out["zone_logits"]
    if use_legal_masks:
        if spell_mask is None:
            spell_mask = _spell_mask_for_slots(global_vec, card_action)
        card_logits, zone_logits = apply_legal_masks(
            card_logits,
            zone_logits,
            legal_card_mask=card_mask,
            legal_tile_mask=tile_mask,
            is_spell_mask=spell_mask,
        )
    return card_logits, zone_logits, out


def _evaluate_factored_actions(
    model: ClashRoyaleNet,
    spatial: torch.Tensor,
    global_vec: torch.Tensor,
    card_mask: torch.Tensor,
    tile_mask: torch.Tensor,
    card_action: torch.Tensor,
    zone_action: torch.Tensor,
    use_legal_masks: bool = True,
    spell_mask: torch.Tensor | None = None,
    need_ctx: bool = False,
) -> dict[str, torch.Tensor]:
    """Re-evaluate stored actions under the current policy for the PPO loss + aux heads."""
    ctx_tensor: torch.Tensor | None = None
    if need_ctx and hasattr(model, "encode"):
        encoded = model.encode(spatial, global_vec)
        ctx_tensor = encoded["ctx"]
        assert ctx_tensor is not None
        raw_card = encoded["card_logits"]
        assert raw_card is not None
        raw_zone = model.decode_zone_logits(encoded, card_choice=card_action)
        out: dict[str, torch.Tensor] = {
            "card_logits": raw_card,
            "zone_logits": raw_zone,
            "win_logit": model.win_head(ctx_tensor),
            "enemy_elixir": 10.0 * torch.sigmoid(model.enemy_elixir_head(ctx_tensor)),
        }
        if getattr(model, "opp_hand_belief_head", None) is not None:
            out["opp_hand_logits"] = model.opp_hand_belief_head(ctx_tensor)
        critic = _critic_outputs(model, ctx_tensor)
        out["value"] = critic["value"]
        for key in ("value_short_logits", "value_long_logits"):
            if key in critic:
                out[key] = critic[key]
        card_logits, zone_logits = raw_card, raw_zone
        if use_legal_masks:
            if spell_mask is None:
                spell_mask = _spell_mask_for_slots(global_vec, card_action)
            card_logits, zone_logits = apply_legal_masks(
                card_logits,
                zone_logits,
                legal_card_mask=card_mask,
                legal_tile_mask=tile_mask,
                is_spell_mask=spell_mask,
            )
    else:
        card_logits, zone_logits, out = _masked_policy_logits(
            model, spatial, global_vec, card_mask, tile_mask, card_action, use_legal_masks, spell_mask
        )
    card_dist = torch.distributions.Categorical(logits=card_logits)
    zone_dist = torch.distributions.Categorical(logits=zone_logits)

    card_logp = card_dist.log_prob(card_action)
    zone_logp = zone_dist.log_prob(zone_action)
    is_play = (card_action > 0).to(card_logp.dtype)
    card_ent = card_dist.entropy()
    zone_ent = zone_dist.entropy()

    result = {
        "logp": card_logp + is_play * zone_logp,
        "card_logp": card_logp,
        "zone_logp": zone_logp,
        "entropy": card_ent + is_play * zone_ent,
        "card_entropy": card_ent,
        "zone_entropy": zone_ent,
        "is_play": is_play,
        "card_logits": card_logits,
        "zone_logits": zone_logits,
        "value": out["value"].reshape(-1),
        "win_logit": out["win_logit"].reshape(-1),
        "enemy_elixir": out["enemy_elixir"].reshape(-1),
    }
    if ctx_tensor is not None:
        result["ctx"] = ctx_tensor
    for key in ("value_short_logits", "value_long_logits", "opp_hand_logits"):
        if key in out:
            result[key] = out[key]
    return result


def _policy_kl_terms(
    p_card: torch.Tensor,
    p_zone: torch.Tensor,
    q_card: torch.Tensor,
    q_zone: torch.Tensor,
    is_play: torch.Tensor,
    choice_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Factored ``KL(p || q)`` = card KL (over decision ticks) + zone KL (over play ticks)."""
    kl_card = kl_from_logits(p_card, q_card)
    kl_zone = kl_from_logits(p_zone, q_zone)
    card_term = _masked_mean(kl_card, choice_weight) if choice_weight is not None else kl_card.mean()
    return card_term + _masked_mean(kl_zone, is_play)


def _ppo_update(
    model: ClashRoyaleNet,
    optimizer: torch.optim.Optimizer,
    rollout: dict[str, torch.Tensor],
    ppo_epochs: int,
    minibatch_size: int,
    clip_eps: float,
    value_coef: float,
    entropy_coef: float,
    aux_win_coef: float,
    aux_elixir_coef: float,
    max_grad_norm: float,
    use_legal_masks: bool,
    use_aux_heads: bool,
    *,
    policy_loss_type: str = "spo",
    clip_eps_high: float = 0.28,
    dual_clip_c: float = 3.0,
    zone_entropy_weight: float = 0.15,
    target_kl: float | None = 0.02,
    mirror_coef: float = 0.0,
    bc_anchor: torch.nn.Module | None = None,
    kickstart_coef: float = 0.0,
    magnet: torch.nn.Module | None = None,
    magnet_kl_coef: float = 0.0,
    theta0: list[torch.Tensor] | None = None,
    l2_init_coef: float = 0.0,
    critic_only: bool = False,
    aux_belief_coef: float = 0.15,
    repo_coef: float = 0.0,
    oomd_coef: float = 0.0,
    oomd_state: list[torch.Tensor | None] | None = None,
    card_q_head: CardQHead | None = None,
    card_q_opt: torch.optim.Optimizer | None = None,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Run PPO-family minibatch epochs.

    Frontier additions: SPO / CISPO / dual-clip surrogates, forced-wait masking of the policy gradient
    and card entropy, decoupled zone entropy, per-minibatch advantage normalisation, approx-KL early
    stopping, DrAC/RAD mirror regularisation, annealed kickstarting KL-to-BC, NashPG / IMMD magnet KL,
    OOMD optimistic gradients, PACT prefix-consistent (card -> zone) advantages, L2-Init, HL-Gauss
    dual-gamma critics and a critic-only warmup mode.
    """
    model.train()
    total_samples = rollout["spatial"].shape[0]
    device = rollout["spatial"].device
    adv_all = rollout["advantages"]
    returns_blend = rollout["returns"]
    returns_short = rollout.get("returns_short", returns_blend)
    returns_long = rollout.get("returns_long", returns_blend)
    if "has_choice" in rollout:
        has_choice_all = rollout["has_choice"].to(torch.bool)
    else:
        has_choice_all = rollout["card_mask"][:, 1:].any(dim=-1)

    stats: dict[str, list[float]] = {
        k: []
        for k in (
            "loss", "pg_loss", "vf_loss", "entropy", "approx_kl", "mirror_loss",
            "kickstart_kl", "magnet_kl", "l2_init", "clipfrac", "belief_loss",
        )
    }
    mb_size = max(1, min(minibatch_size, total_samples))
    epochs_run = 0
    early_stopped = False

    for _epoch in range(ppo_epochs):
        epochs_run += 1
        epoch_kls: list[float] = []
        perm = torch.randperm(total_samples, device=device)
        for start in range(0, total_samples, mb_size):
            idx = perm[start : start + mb_size]
            sp_b = rollout["spatial"][idx]
            gv_b = rollout["global_vec"][idx]
            cm_b = rollout["card_mask"][idx]
            tm_b = rollout["tile_mask"][idx]
            ca_b = rollout["card_action"][idx]
            za_b = rollout["zone_action"][idx]
            ret_s, ret_l, ret_b = returns_short[idx], returns_long[idx], returns_blend[idx]

            if critic_only:
                # Critic warmup: trunk + actor frozen; only the value head(s) receive gradients.
                with torch.no_grad():
                    ctx = model.encode(sp_b, gv_b)["ctx"]
                assert ctx is not None
                critic = _critic_outputs(model, ctx.detach())
                vf_loss = value_loss(model, critic, ret_s, ret_l, ret_b)
                loss = value_coef * vf_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                head_params = [p for p in model.value_head.parameters() if p.grad is not None]
                if head_params:
                    torch.nn.utils.clip_grad_norm_(head_params, max_grad_norm)
                optimizer.step()
                stats["loss"].append(float(loss.detach().item()))
                stats["vf_loss"].append(float(vf_loss.detach().item()))
                continue

            spell_b = _spell_mask_for_slots(gv_b, ca_b) if use_legal_masks else None
            use_pact = (
                card_q_head is not None
                and "old_card_logp" in rollout
                and "old_zone_logp" in rollout
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                ev = _evaluate_factored_actions(
                    model, sp_b, gv_b, cm_b, tm_b, ca_b, za_b,
                    use_legal_masks=use_legal_masks, spell_mask=spell_b, need_ctx=use_pact,
                )
            if use_bf16 and device.type == "cuda":
                ev = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ev.items()}
            hc = has_choice_all[idx].to(ev["logp"].dtype)
            log_ratio = ev["logp"] - rollout["old_logp"][idx]
            ratio = torch.exp(log_ratio)

            # Per-minibatch advantage normalisation over decision ticks only.
            mb_adv = adv_all[idx]
            sel = hc > 0.5
            if int(sel.sum().item()) > 1:
                ref = mb_adv[sel]
                mb_adv = (mb_adv - ref.mean()) / (ref.std(unbiased=False) + 1e-8)
            if repo_coef > 0.0:
                mb_adv = repo_adjust_advantages(mb_adv, rollout["old_logp"][idx], repo_coef, sel)

            if use_pact and "ctx" in ev and card_q_head is not None:
                # PACT prefix-consistent (card -> zone) credit assignment:
                # A_card = Q(s, a_card) - V(s) on decision ticks; A_zone = R - Q(s, a_card) on play ticks.
                with torch.no_grad():
                    q_all = card_q_head(ev["ctx"].detach())
                    q_card = q_all.gather(1, ca_b.unsqueeze(1)).squeeze(1)
                    adv_card = q_card - ev["value"].detach()
                    adv_zone = ret_b - q_card
                    if int(sel.sum().item()) > 1:
                        rc = adv_card[sel]
                        adv_card = (adv_card - rc.mean()) / (rc.std(unbiased=False) + 1e-8)
                    play_sel = ev["is_play"] > 0.5
                    if int(play_sel.sum().item()) > 1:
                        rz = adv_zone[play_sel]
                        adv_zone = (adv_zone - rz.mean()) / (rz.std(unbiased=False) + 1e-8)
                    # Blend 50/50 with GAE advantage on card head so early-training Q noise never stalls card learning.
                    adv_card = 0.5 * mb_adv + 0.5 * adv_card
                ratio_card = torch.exp(ev["card_logp"] - rollout["old_card_logp"][idx])
                ratio_zone = torch.exp(ev["zone_logp"] - rollout["old_zone_logp"][idx])
                pg_card = _masked_mean(
                    policy_loss_per_sample(
                        ratio_card, adv_card, clip_eps, policy_loss_type,
                        clip_eps_high=clip_eps_high, dual_clip_c=dual_clip_c,
                    ),
                    hc,
                )
                pg_zone = _masked_mean(
                    policy_loss_per_sample(
                        ratio_zone, adv_zone, clip_eps, policy_loss_type,
                        clip_eps_high=clip_eps_high, dual_clip_c=dual_clip_c,
                    ),
                    ev["is_play"],
                )
                pg_loss = pg_card + pg_zone
            else:
                pg_per = policy_loss_per_sample(
                    ratio, mb_adv, clip_eps, policy_loss_type, clip_eps_high=clip_eps_high, dual_clip_c=dual_clip_c
                )
                pg_loss = _masked_mean(pg_per, hc)

            card_ent = _masked_mean(ev["card_entropy"], hc)
            zone_ent = _masked_mean(ev["zone_entropy"], ev["is_play"])
            ent = card_ent + zone_entropy_weight * zone_ent

            vf_loss = value_loss(model, ev, ret_s, ret_l, ret_b)
            loss = pg_loss + value_coef * vf_loss - entropy_coef * ent

            if use_aux_heads:
                win_valid = rollout["win_valid"][idx] > 0.5
                if bool(win_valid.any()) and aux_win_coef > 0.0:
                    win_loss = F.binary_cross_entropy_with_logits(
                        ev["win_logit"][win_valid],
                        rollout["win_target"][idx][win_valid],
                    )
                    loss = loss + aux_win_coef * win_loss
                ex_valid = rollout["elixir_valid"][idx] > 0.5
                if bool(ex_valid.any()) and aux_elixir_coef > 0.0:
                    ex_loss = F.mse_loss(
                        ev["enemy_elixir"][ex_valid],
                        rollout["elixir_target"][idx][ex_valid],
                    )
                    loss = loss + aux_elixir_coef * ex_loss

            # Ataraxos supervised opponent-hand belief loss (only if the model exposes the head).
            if (
                use_aux_heads
                and aux_belief_coef > 0.0
                and "opp_hand_logits" in ev
                and "opp_hand" in rollout
            ):
                hand_valid = rollout["opp_hand_valid"][idx] > 0.5 if "opp_hand_valid" in rollout else None
                if hand_valid is None or bool(hand_valid.any()):
                    h_logits, h_tgt = ev["opp_hand_logits"], rollout["opp_hand"][idx]
                    if hand_valid is not None:
                        h_logits, h_tgt = h_logits[hand_valid], h_tgt[hand_valid]
                    belief_loss = F.binary_cross_entropy_with_logits(h_logits, h_tgt.to(h_logits.dtype))
                    loss = loss + aux_belief_coef * belief_loss
                    stats["belief_loss"].append(float(belief_loss.detach().item()))

            # DrAC / RAD: pi(f(s)) should equal f(pi(s)) and V(f(s)) = V(s). Uses no ratio,
            # so it is safe with the stored (un-mirrored) old_log_prob.
            if mirror_coef > 0.0:
                sp_m, gv_m, cm_m, tm_m, _ = mirror_batch(sp_b, gv_b, cm_b, tm_b, None)
                card_m, zone_m, out_m = _masked_policy_logits(
                    model, sp_m, gv_m, cm_m, tm_m, ca_b, use_legal_masks, spell_b
                )
                kl_mirror = _policy_kl_terms(
                    ev["card_logits"].detach(),
                    mirror_zone_logits(ev["zone_logits"].detach()),
                    card_m,
                    zone_m,
                    ev["is_play"],
                    hc,
                )
                mse_v_mirror = F.mse_loss(out_m["value"].reshape(-1), ev["value"].detach())
                mirror_loss = kl_mirror + mse_v_mirror
                loss = loss + mirror_coef * mirror_loss
                stats["mirror_loss"].append(float(mirror_loss.detach().item()))

            # Annealed kickstarting (Schmitt et al. 2018): KL(pi_BC || pi) on legal-masked logits.
            if bc_anchor is not None and kickstart_coef > 0.0:
                with torch.no_grad():
                    a_card, a_zone, _ = _masked_policy_logits(
                        bc_anchor, sp_b, gv_b, cm_b, tm_b, ca_b, use_legal_masks, spell_b
                    )
                ks_kl = _policy_kl_terms(a_card, a_zone, ev["card_logits"], ev["zone_logits"], ev["is_play"], hc)
                loss = loss + kickstart_coef * ks_kl
                stats["kickstart_kl"].append(float(ks_kl.detach().item()))

            # NashPG moving magnet: KL(pi || pi_magnet).
            if magnet is not None and magnet_kl_coef > 0.0:
                with torch.no_grad():
                    m_card, m_zone, _ = _masked_policy_logits(
                        magnet, sp_b, gv_b, cm_b, tm_b, ca_b, use_legal_masks, spell_b
                    )
                mag_kl = _policy_kl_terms(ev["card_logits"], ev["zone_logits"], m_card, m_zone, ev["is_play"], hc)
                loss = loss + magnet_kl_coef * mag_kl
                stats["magnet_kl"].append(float(mag_kl.detach().item()))

            if theta0 is not None and l2_init_coef > 0.0:
                l2 = l2_init_penalty(model, theta0)
                loss = loss + l2_init_coef * l2
                stats["l2_init"].append(float(l2.detach().item()))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if oomd_state is not None and oomd_coef > 0.0:
                apply_oomd_(model, oomd_state, oomd_coef)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            # PACT actor-before-critic update for the training-only prefix Q(s, a_card) head.
            if use_pact and "ctx" in ev and card_q_head is not None and card_q_opt is not None:
                q_pred = card_q_head(ev["ctx"].detach()).gather(1, ca_b.unsqueeze(1)).squeeze(1)
                q_loss = F.smooth_l1_loss(q_pred, ret_b.detach())
                card_q_opt.zero_grad(set_to_none=True)
                q_loss.backward()
                torch.nn.utils.clip_grad_norm_(card_q_head.parameters(), max_grad_norm)
                card_q_opt.step()

            with torch.no_grad():
                kl_per = (ratio - 1.0) - log_ratio
                approx_kl = float(_masked_mean(kl_per, hc).item())
                clipfrac = float(_masked_mean(((ratio - 1.0).abs() > clip_eps).to(hc.dtype), hc).item())
            epoch_kls.append(approx_kl)
            stats["loss"].append(float(loss.detach().item()))
            stats["pg_loss"].append(float(pg_loss.detach().item()))
            stats["vf_loss"].append(float(vf_loss.detach().item()))
            stats["entropy"].append(float(ent.detach().item()))
            stats["approx_kl"].append(approx_kl)
            stats["clipfrac"].append(clipfrac)

        if (
            not critic_only
            and target_kl is not None
            and target_kl > 0.0
            and epoch_kls
            and float(np.mean(epoch_kls)) > target_kl
        ):
            early_stopped = True
            break

    summary = {k: (float(np.mean(v)) if v else 0.0) for k, v in stats.items()}
    summary["epochs_run"] = float(epochs_run)
    summary["early_stopped"] = float(early_stopped)
    summary["critic_only"] = float(critic_only)
    return summary


EpisodeEndFn = Callable[[int, float], None]


def _collect_rollout(
    vec_env: Any,
    model: ClashRoyaleNet,
    stack_mgr: FrameStackManager,
    obs: dict[str, np.ndarray],
    rollout_steps: int,
    gamma: float,
    gae_lambda: float,
    use_legal_masks: bool,
    device: torch.device,
    ep_returns_running: np.ndarray,
    completed_returns: list[float],
    completed_wins: list[float],
    *,
    gamma_short: float | None = None,
    gamma_long: float | None = None,
    adv_short_weight: float = 0.3,
    episode_end_fn: EpisodeEndFn | None = None,
    reward_scaler: RunningRewardScaler | None = None,
    opp_id_fn: Callable[[int], str | None] | None = None,
    adv_stats_fn: Callable[[dict[str, float]], None] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Collect a vectorised rollout and compute dual-gamma GAE advantages and aux targets.

    ``episode_end_fn(env_idx, main_win)`` fires right after an env finishes an episode (it has
    already auto-reset), which is the ONLY point where opponents may be swapped.
    """
    model.eval()
    num_envs = vec_env.num_envs
    c_in = SINGLE_FRAME_CHANNELS * stack_mgr.frame_stack
    g_short = float(gamma if gamma_short is None else gamma_short)
    g_long = float(gamma if gamma_long is None else gamma_long)
    w_short = float(adv_short_weight)
    w_long = 1.0 - w_short

    buf_spatial = np.zeros((rollout_steps, num_envs, c_in, 16, 12), dtype=np.float32)
    buf_global = np.zeros((rollout_steps, num_envs, 20), dtype=np.float32)
    buf_cm = np.zeros((rollout_steps, num_envs, 5), dtype=np.bool_)
    buf_tm = np.zeros((rollout_steps, num_envs, 8, 12), dtype=np.bool_)
    buf_card = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    buf_zone = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    buf_logp = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_card_logp = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_zone_logp = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_val_s = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_val_l = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_rew = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_done = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_elixir = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_elixir_valid = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_win = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_win_valid = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_opp_hand = np.zeros((rollout_steps, num_envs, 8), dtype=np.float32)
    buf_opp_hand_valid = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_opp_ids: list[list[str | None]] = []
    hand_fn = getattr(vec_env, "current_opp_hand_multihot", None)

    ep_step_starts = [0 for _ in range(num_envs)]
    stacked = stack_mgr.current_view()
    dict_actions = bool(getattr(vec_env, "accepts_dict_actions", False))

    for t in range(rollout_steps):
        gvec = obs["global_vector"]
        cm = obs.get("legal_card_mask")
        if cm is None:
            cm = infer_legal_card_mask(torch.from_numpy(gvec)).numpy()
        tm = obs.get("legal_tile_mask")
        if tm is None:
            tm = infer_legal_tile_mask(torch.from_numpy(stacked)).numpy()

        buf_spatial[t] = stacked
        buf_global[t] = gvec
        buf_cm[t] = cm.astype(np.bool_, copy=False)
        buf_tm[t] = tm.astype(np.bool_, copy=False)
        if callable(hand_fn):
            buf_opp_hand[t] = hand_fn()
            buf_opp_hand_valid[t] = 1.0
        if opp_id_fn is not None:
            buf_opp_ids.append([opp_id_fn(i) for i in range(num_envs)])

        with torch.inference_mode():
            act_out = _sample_factored_actions(
                model,
                torch.from_numpy(buf_spatial[t]).to(device),
                torch.from_numpy(buf_global[t]).to(device),
                torch.from_numpy(buf_cm[t]).to(device),
                torch.from_numpy(buf_tm[t]).to(device),
                use_legal_masks=use_legal_masks,
                deterministic=False,
            )

        # Batch device-to-host transfers (2 syncs per step instead of 7).
        act_int = torch.stack((act_out["card_action"], act_out["zone_action"]), dim=0).cpu().numpy()
        act_flt = torch.stack(
            (
                act_out["logp"],
                act_out["card_logp"],
                act_out["zone_logp"],
                act_out["value_short"],
                act_out["value_long"],
            ),
            dim=0,
        ).cpu().numpy()
        cards, zones = act_int[0], act_int[1]
        buf_card[t] = cards
        buf_zone[t] = zones
        buf_logp[t] = act_flt[0]
        buf_card_logp[t] = act_flt[1]
        buf_zone_logp[t] = act_flt[2]
        buf_val_s[t] = act_flt[3]
        buf_val_l[t] = act_flt[4]

        if dict_actions:
            play_mask = cards != 0
            actions: Any = {
                "action_card_slot": cards,
                "action_zone_xy": np.stack(
                    (
                        np.where(play_mask, zones // TACTICAL_COLS, 0),
                        np.where(play_mask, zones % TACTICAL_COLS, 0),
                    ),
                    axis=1,
                ),
            }
        else:
            actions = [
                {
                    "action_card_slot": int(cards[i]),
                    "action_zone_xy": (
                        [0, 0]
                        if int(cards[i]) == 0
                        else [int(zones[i]) // TACTICAL_COLS, int(zones[i]) % TACTICAL_COLS]
                    ),
                }
                for i in range(num_envs)
            ]

        next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)
        dones = np.logical_or(terminateds, truncateds)

        buf_rew[t] = rewards
        buf_done[t] = dones.astype(np.float32)
        ep_returns_running += rewards

        for i in range(num_envs):
            info_i = infos[i]
            final_info = info_i.get("final_info", info_i) if dones[i] else info_i
            if "enemy_elixir" in final_info:
                buf_elixir[t, i] = float(np.clip(final_info["enemy_elixir"], 0.0, 10.0))
                buf_elixir_valid[t, i] = 1.0
            if not callable(hand_fn) and "opp_hand_multihot" in final_info:
                buf_opp_hand[t, i] = np.asarray(final_info["opp_hand_multihot"], dtype=np.float32)
                buf_opp_hand_valid[t, i] = 1.0
            if dones[i]:
                win_val = float(final_info.get("win", 0.5))
                completed_returns.append(float(ep_returns_running[i]))
                completed_wins.append(win_val)
                buf_win[ep_step_starts[i] : t + 1, i] = win_val
                buf_win_valid[ep_step_starts[i] : t + 1, i] = 1.0
                ep_returns_running[i] = 0.0
                ep_step_starts[i] = t + 1
                if episode_end_fn is not None:
                    episode_end_fn(i, win_val)

        stacked = stack_mgr.step_update_inplace(next_obs["spatial_grid"], dones)
        obs = next_obs

    with torch.inference_mode():
        enc_last = model.encode(
            torch.from_numpy(stacked).to(device),
            torch.from_numpy(obs["global_vector"]).to(device),
        )
        assert enc_last["ctx"] is not None
        last_critic = _critic_outputs(model, enc_last["ctx"])
        next_val_s = last_critic["value_short"].cpu().numpy()
        next_val_l = last_critic["value_long"].cpu().numpy()

    gae_rew = reward_scaler(buf_rew) if reward_scaler is not None else buf_rew
    adv_s, ret_s = compute_gae(gae_rew, buf_val_s, buf_done, next_val_s, g_short, gae_lambda)
    adv_l, ret_l = compute_gae(gae_rew, buf_val_l, buf_done, next_val_l, g_long, gae_lambda)
    advantages = (w_short * adv_s + w_long * adv_l).astype(np.float32)

    if adv_stats_fn is not None and buf_opp_ids:
        sums: dict[str, list[float]] = {}
        abs_adv = np.abs(advantages)
        for t_i, row in enumerate(buf_opp_ids):
            for e_i, oid in enumerate(row):
                if oid is not None:
                    sums.setdefault(oid, []).append(float(abs_adv[t_i, e_i]))
        if sums:
            adv_stats_fn({k: float(np.mean(v)) for k, v in sums.items()})
    returns = (w_short * ret_s + w_long * ret_l).astype(np.float32)

    flat_n = rollout_steps * num_envs

    def _t(arr: np.ndarray, *shape: int) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr).reshape(flat_n, *shape)).to(device)

    batch = {
        "spatial": _t(buf_spatial, c_in, 16, 12),
        "global_vec": _t(buf_global, 20),
        "card_mask": _t(buf_cm, 5),
        "tile_mask": _t(buf_tm, 8, 12),
        "card_action": _t(buf_card),
        "zone_action": _t(buf_zone),
        "old_logp": _t(buf_logp),
        "old_card_logp": _t(buf_card_logp),
        "old_zone_logp": _t(buf_zone_logp),
        "advantages": _t(advantages),
        "returns": _t(returns),
        "returns_short": _t(ret_s.astype(np.float32)),
        "returns_long": _t(ret_l.astype(np.float32)),
        "has_choice": _t(buf_cm[..., 1:].any(axis=-1)),
        "win_target": _t(buf_win),
        "win_valid": _t(buf_win_valid),
        "elixir_target": _t(buf_elixir),
        "elixir_valid": _t(buf_elixir_valid),
        "opp_hand": _t(buf_opp_hand, 8),
        "opp_hand_valid": _t(buf_opp_hand_valid),
    }
    return batch, obs


class LeagueManager:
    """Multi-agent self-play league with live PFSP (Vinyals et al., 2019).

    Main-agent opponents are sampled per episode: ``p_latest`` (55%) frozen copy of the latest main,
    ``p_pfsp`` (30%) prioritised fictitious self-play over frozen snapshots + exploiters weighted by
    ``(1 - x)^2`` where ``x`` is the main agent's EMA win-rate against that opponent, and the
    remainder (15%) scripted bots. ``env_opp_id`` tracks which opponent each env currently faces, and
    opponents are only ever swapped in :meth:`on_episode_end` (never mid-episode).

    ``snapshot_losses[k]`` is the EMA *loss rate of the main agent* against ``snapshots[k]``
    (i.e. ``1 - x``), initialised at 0.5.
    """

    LATEST_ID = "latest"

    def __init__(
        self,
        variant: str,
        frame_stack: int,
        lr: float,
        device: torch.device,
        max_snapshots: int = 8,
        seed: int = 42,
        num_envs: int = 0,
        ema_alpha: float = 0.1,
        p_latest: float = 0.55,
        p_pfsp: float = 0.30,
    ) -> None:
        self.variant = variant
        self.frame_stack = frame_stack
        self.device = device
        self.max_snapshots = max(2, int(max_snapshots))
        self.rng = np.random.default_rng(seed)
        self.ema_alpha = float(ema_alpha)
        self.p_latest = float(p_latest)
        self.p_pfsp = float(p_pfsp)

        self.exploiters: list[ClashRoyaleNet] = [
            build_model(variant=variant).to(device),
            build_model(variant=variant).to(device),
        ]
        self.exploiter_opts: list[torch.optim.Optimizer] = [
            torch.optim.AdamW(exp.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-5, weight_decay=0.0)
            for exp in self.exploiters
        ]
        self.exploiter_losses: list[float] = [0.5 for _ in self.exploiters]
        self.snapshots: list[dict[str, torch.Tensor]] = []
        self.snapshot_ids: list[int] = []
        self.snapshot_losses: list[float] = []
        # SEC (Self-Evolving Curriculum, ICLR 2026): per-opponent TD(0) EMA of mean |advantage|.
        self.snapshot_adv_ema: list[float] = []
        self.exploiter_adv_ema: list[float] = [1.0 for _ in self.exploiters]
        self.sec_alpha = 0.15
        self._next_snapshot_id = 0
        self._snapshot_cache: dict[int, ClashRoyaleNet] = {}
        self._latest_model: ClashRoyaleNet | None = None
        self.env_opp_id: list[str] = ["scripted:passive" for _ in range(max(0, int(num_envs)))]
        self.episodes_recorded = 0
        self.swap_log: list[tuple[int, str, str]] = []  # (env_idx, old_id, new_id)

    # -- pool management ---------------------------------------------------------------------

    def add_snapshot(self, model: ClashRoyaleNet) -> int:
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        snap_id = self._next_snapshot_id
        self._next_snapshot_id += 1
        self.snapshots.append(state)
        self.snapshot_ids.append(snap_id)
        self.snapshot_losses.append(0.5)
        self.snapshot_adv_ema.append(1.0)
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)
            old_id = self.snapshot_ids.pop(0)
            self.snapshot_losses.pop(0)
            self.snapshot_adv_ema.pop(0)
            self._snapshot_cache.pop(old_id, None)
        return snap_id

    def seed_exploiters_from(self, main_model: ClashRoyaleNet) -> None:
        """Clone current main weights into exploiter 0 while keeping exploiter 1 fresh."""
        state = {k: v.detach().cpu().clone() for k, v in main_model.state_dict().items()}
        self.exploiters[0].load_state_dict(state, strict=True)

    def refresh_latest(self, model: ClashRoyaleNet) -> None:
        """Freeze a CPU copy of the current main agent for 'latest self' opponents."""
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if self._latest_model is None:
            clone = build_model(variant=self.variant).to("cpu").eval()
            for p in clone.parameters():
                p.requires_grad_(False)
            self._latest_model = clone  # type: ignore[assignment]
        self._latest_model.load_state_dict(state, strict=True)

    def set_num_envs(self, num_envs: int, default_id: str = "scripted:passive") -> None:
        self.env_opp_id = [default_id for _ in range(int(num_envs))]

    # -- PFSP ----------------------------------------------------------------------------------

    def _pfsp_candidates(self) -> list[tuple[str, float]]:
        cands = [(f"snap:{sid}", loss) for sid, loss in zip(self.snapshot_ids, self.snapshot_losses)]
        cands += [(f"exploiter:{k}", loss) for k, loss in enumerate(self.exploiter_losses)]
        return cands

    @staticmethod
    def pfsp_weight(main_win_rate: float) -> float:
        """AlphaStar f_hard: ``(1 - x)^2`` (+ small floor so solved opponents are revisited)."""
        x = float(np.clip(main_win_rate, 0.0, 1.0))
        return (1.0 - x) ** 2 + 1e-3

    def _adv_emas(self) -> list[float]:
        return list(self.snapshot_adv_ema) + list(self.exploiter_adv_ema)

    def update_adv_ema(self, mean_abs_adv: dict[str, float]) -> None:
        """SEC TD(0) bandit update: ``ema <- 0.85 * ema + 0.15 * mean|A|`` per opponent id."""
        a = self.sec_alpha
        for opp_id, val in mean_abs_adv.items():
            if opp_id.startswith("snap:"):
                sid = int(opp_id.split(":", 1)[1])
                if sid in self.snapshot_ids:
                    k = self.snapshot_ids.index(sid)
                    self.snapshot_adv_ema[k] = (1.0 - a) * self.snapshot_adv_ema[k] + a * float(val)
            elif opp_id.startswith("exploiter:"):
                k = int(opp_id.split(":", 1)[1])
                if 0 <= k < len(self.exploiter_adv_ema):
                    self.exploiter_adv_ema[k] = (1.0 - a) * self.exploiter_adv_ema[k] + a * float(val)

    @staticmethod
    def sec_priority(main_win_rate: float, adv_ema: float, max_adv_ema: float) -> float:
        """``0.7 * max(0.05, 1 - wr)^2 + 0.3 * adv_ema / max_adv_ema``."""
        learn = adv_ema / max_adv_ema if max_adv_ema > 0.0 else 0.0
        return 0.7 * max(0.05, 1.0 - float(main_win_rate)) ** 2 + 0.3 * learn

    def pfsp_probs(self) -> tuple[list[str], np.ndarray]:
        cands = self._pfsp_candidates()
        ids = [c[0] for c in cands]
        emas = self._adv_emas()
        max_ema = max(emas) if emas else 1.0
        weights = np.asarray(
            [self.sec_priority(1.0 - loss, ema, max_ema) for (_, loss), ema in zip(cands, emas)],
            dtype=np.float64,
        )
        return ids, weights / weights.sum()

    def record_result(self, opp_id: str, main_win: float) -> None:
        """Live EMA update of the main agent's loss rate vs a league opponent."""
        loss = 1.0 - float(np.clip(main_win, 0.0, 1.0))
        a = self.ema_alpha
        if opp_id.startswith("snap:"):
            sid = int(opp_id.split(":", 1)[1])
            if sid in self.snapshot_ids:
                k = self.snapshot_ids.index(sid)
                self.snapshot_losses[k] = (1.0 - a) * self.snapshot_losses[k] + a * loss
        elif opp_id.startswith("exploiter:"):
            k = int(opp_id.split(":", 1)[1])
            if 0 <= k < len(self.exploiter_losses):
                self.exploiter_losses[k] = (1.0 - a) * self.exploiter_losses[k] + a * loss
        self.episodes_recorded += 1

    # -- opponent construction -----------------------------------------------------------------

    def _policy_opponent(self, net: ClashRoyaleNet) -> PolicyOpponent:
        return PolicyOpponent(net, frame_stack=self.frame_stack, deterministic=False, device="cpu")

    def _build_opponent(self, opp_id: str, seed: int) -> Any:
        if opp_id == self.LATEST_ID:
            assert self._latest_model is not None
            return self._policy_opponent(self._latest_model)
        if opp_id.startswith("snap:"):
            sid = int(opp_id.split(":", 1)[1])
            net = self._snapshot_cache.get(sid)
            if net is None:
                net = build_model(variant=self.variant).to("cpu").eval()  # type: ignore[assignment]
                net.load_state_dict(self.snapshots[self.snapshot_ids.index(sid)], strict=True)
                for p in net.parameters():
                    p.requires_grad_(False)
                self._snapshot_cache[sid] = net
            return self._policy_opponent(net)
        if opp_id.startswith("exploiter:"):
            k = int(opp_id.split(":", 1)[1])
            net = build_model(variant=self.variant).to("cpu").eval()  # type: ignore[assignment]
            net.load_state_dict(
                {kk: v.detach().cpu().clone() for kk, v in self.exploiters[k].state_dict().items()}, strict=True
            )
            for p in net.parameters():
                p.requires_grad_(False)
            return self._policy_opponent(net)
        kind = opp_id.split(":", 1)[1] if ":" in opp_id else "passive"
        return _make_scripted_opponent(kind, seed=seed)

    def sample_opponent_id(self) -> str:
        """55% latest self, 30% PFSP, 15% scripted (latest-self share folds into PFSP until set)."""
        roll = float(self.rng.random())
        p_latest = self.p_latest if self._latest_model is not None else 0.0
        p_pfsp = self.p_pfsp + (self.p_latest - p_latest)
        if roll < p_latest:
            return self.LATEST_ID
        if roll < p_latest + p_pfsp:
            ids, probs = self.pfsp_probs()
            if ids:
                return ids[int(self.rng.choice(len(ids), p=probs))]
        scripted_pool = ("passive", "aggro", "heavy")
        return f"scripted:{scripted_pool[int(self.rng.integers(0, len(scripted_pool)))]}"

    def sample_opponent_with_id(self, seed: int) -> tuple[Any, str]:
        opp_id = self.sample_opponent_id()
        return self._build_opponent(opp_id, seed), opp_id

    def sample_opponent(self, seed: int) -> Any:
        """Backward-compatible: sample a league opponent object."""
        return self.sample_opponent_with_id(seed)[0]

    # -- episode-boundary assignment -----------------------------------------------------------

    def assign(self, vec_env: Any, env_idx: int, seed: int) -> str:
        opp, opp_id = self.sample_opponent_with_id(seed)
        if hasattr(opp, "reset"):
            opp.reset()
        vec_env.set_opponent(opp, env_idx=env_idx)
        while len(self.env_opp_id) <= env_idx:
            self.env_opp_id.append("scripted:passive")
        old = self.env_opp_id[env_idx]
        self.env_opp_id[env_idx] = opp_id
        self.swap_log.append((env_idx, old, opp_id))
        return opp_id

    def on_episode_end(self, env_idx: int, main_win: float, vec_env: Any, seed: int) -> str:
        """Record the finished episode's result, then (and only then) swap that env's opponent."""
        if env_idx < len(self.env_opp_id):
            self.record_result(self.env_opp_id[env_idx], main_win)
        return self.assign(vec_env, env_idx, seed)


@torch.inference_mode()
def evaluate_policy(
    model: ClashRoyaleNet,
    eval_episodes: int,
    frame_stack: int,
    reward_config: dict[str, float] | None,
    use_domain_rand: bool,
    seed: int,
    device: torch.device,
    opponents: tuple[str, ...] = ("passive", "aggro", "heavy"),
) -> dict[str, float]:
    """Evaluate a policy deterministically against benchmark opponents."""
    from sim.league_domain_rand import DomainRandomizationWrapper
    from sim.league_env import ClashRoyaleEnv

    model.eval()
    wins: list[float] = []
    returns: list[float] = []
    n_eps = max(1, int(eval_episodes))

    for ep in range(n_eps):
        opp_name = opponents[ep % len(opponents)]
        opp = _make_scripted_opponent(opp_name, seed=seed + ep)
        base = ClashRoyaleEnv(opponent=opp, reward_config=reward_config, seed=seed + ep * 17)
        env = DomainRandomizationWrapper(base, seed=seed + ep * 17) if use_domain_rand else base
        obs, _ = env.reset(seed=seed + ep * 17)
        frames: deque[np.ndarray] = deque(maxlen=max(1, frame_stack))
        for _ in range(max(1, frame_stack)):
            frames.append(obs["spatial_grid"].copy())

        ep_ret = 0.0
        done = False
        last_info: dict[str, Any] = {}
        while not done:
            stacked = np.concatenate(list(frames), axis=0) if frame_stack > 1 else obs["spatial_grid"]
            sp_t = torch.from_numpy(stacked).unsqueeze(0).to(device)
            gv_t = torch.from_numpy(obs["global_vector"]).unsqueeze(0).to(device)
            cm = obs.get("legal_card_mask")
            tm = obs.get("legal_tile_mask")
            cm_t = torch.from_numpy(cm.astype(np.bool_)).unsqueeze(0).to(device) if cm is not None else infer_legal_card_mask(gv_t)
            tm_t = torch.from_numpy(tm.astype(np.bool_)).unsqueeze(0).to(device) if tm is not None else infer_legal_tile_mask(sp_t)

            act_out = _sample_factored_actions(
                model,
                sp_t,
                gv_t,
                cm_t,
                tm_t,
                use_legal_masks=True,
                deterministic=True,
            )
            slot = int(act_out["card_action"].item())
            z_idx = int(act_out["zone_action"].item())
            action = {
                "action_card_slot": slot,
                "action_zone_xy": [0, 0] if slot == 0 else [z_idx // TACTICAL_COLS, z_idx % TACTICAL_COLS],
            }
            obs, reward, terminated, truncated, last_info = env.step(action)
            ep_ret += float(reward)
            done = bool(terminated or truncated)
            frames.append(obs["spatial_grid"].copy())

        wins.append(float(last_info.get("win", 0.5)))
        returns.append(ep_ret)

    return {
        "win_rate": float(np.mean(wins)),
        "mean_return": float(np.mean(returns)),
        "episodes": float(n_eps),
    }


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "run"

def _stage_scripted_opponent(stage: int, env_idx: int, seed: int) -> Any:
    if stage == 1:
        return _make_scripted_opponent("passive", seed=seed)
    if stage == 2:
        return _make_scripted_opponent("aggro" if env_idx % 2 == 0 else "heavy", seed=seed)
    return _make_scripted_opponent(("passive", "aggro", "heavy")[env_idx % 3], seed=seed)


def _assign_stage_opponents(
    vec_env: Any,
    stage: int,
    league: LeagueManager | None,
    seed: int,
) -> None:
    """Configure opponents on ALL sub-envs at once.

    Only safe right after a full ``vec_env.reset()``; during training opponents are swapped per env
    at episode boundaries via the rollout ``episode_end_fn`` instead.
    """
    for i in range(vec_env.num_envs):
        if stage == 3 and league is not None:
            league.assign(vec_env, i, seed=seed + i)
        else:
            vec_env.set_opponent(_stage_scripted_opponent(stage, i, seed + i), env_idx=i)


def resolve_critic_warmup_updates(requested: int, total_updates: int) -> int:
    """Scale the critic warmup down for tiny ``--fast`` / short budgets (<= 10% of updates)."""
    requested = max(0, int(requested))
    if requested == 0 or total_updates < 2:
        return 0
    return int(min(requested, max(1, total_updates // 10)))


def kickstart_coef_at(update_idx: int, total_updates: int, coef0: float = 0.25, anneal_frac: float = 0.4) -> float:
    """Linear decay ``coef0 -> 0`` over the first ``anneal_frac`` of updates (1-based ``update_idx``)."""
    horizon = max(1.0, anneal_frac * float(total_updates))
    progress = float(update_idx - 1) / horizon
    return float(coef0 * max(0.0, 1.0 - progress))


def anneal_linear(update_idx: int, total_updates: int, start: float, final_frac: float) -> float:
    """Linear schedule ``start -> final_frac * start`` across the run (1-based ``update_idx``)."""
    frac = float(update_idx - 1) / float(max(1, total_updates - 1))
    frac = min(1.0, max(0.0, frac))
    return float(start * (1.0 - (1.0 - final_frac) * frac))


def train_ppo_league(
    config: dict[str, Any],
    out_dir: str | Path,
    init_ckpt: str | Path | None = None,
    eval_episodes_override: int | None = None,
    total_steps_override: int | None = None,
    audit_logs_dir: str | Path | None = None,
    device_name: str | None = None,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Run Curriculum PPO (+ optional Multi-Agent League Self-Play) from blank weights or a BC warm start."""
    from sim.league_env import VectorizedClashEnv

    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    run_name = str(config.get("run_name", "Final Checkpoint"))
    variant = str(config.get("variant", "final"))
    frame_stack = int(config.get("frame_stack", FRAME_STACK))
    num_envs = int(config.get("num_envs", 4))
    rollout_steps = int(config.get("rollout_steps", 128))
    total_steps = int(total_steps_override if total_steps_override is not None else config.get("total_steps", 200_000))
    ppo_epochs = int(config.get("ppo_epochs", 4))
    minibatch_size = int(config.get("minibatch_size", 128))
    lr = float(config.get("lr", 3e-4))
    gamma = float(config.get("gamma", 0.99))
    gae_lambda = float(config.get("gae_lambda", 0.95))
    clip_eps = float(config.get("clip_eps", 0.2))
    value_coef = float(config.get("value_coef", 0.5))
    entropy_coef = float(config.get("entropy_coef", 0.01))
    aux_win_coef = float(config.get("aux_win_coef", 0.25))
    aux_elixir_coef = float(config.get("aux_elixir_coef", 0.05))
    max_grad_norm = float(config.get("max_grad_norm", 0.5))
    aux_belief_coef = float(config.get("aux_belief_coef", 0.15))
    repo_coef = float(config.get("repo_coef", 0.02))
    use_reward_scaling = bool(config.get("use_reward_scaling", True))

    # Frontier PPO knobs (all overridable from YAML).
    policy_loss_type = str(config.get("policy_loss_type", "spo")).strip().lower()
    if policy_loss_type not in POLICY_LOSS_TYPES and policy_loss_type != "ppo":
        raise ValueError(f"policy_loss_type must be one of {POLICY_LOSS_TYPES}, got {policy_loss_type!r}")
    clip_eps_high = float(config.get("clip_eps_high", 0.28))
    dual_clip_c = float(config.get("dual_clip_c", 3.0))
    zone_entropy_weight = float(config.get("zone_entropy_weight", 0.15))
    target_kl_raw = config.get("target_kl", 0.02)
    target_kl = float(target_kl_raw) if target_kl_raw is not None else None
    lr_final_frac = float(config.get("lr_final_frac", 0.1))
    entropy_final_frac = float(config.get("entropy_final_frac", 0.25))
    use_dual_gamma = bool(config.get("dual_gamma", True))
    gamma_short = float(config.get("gamma_short", 0.95)) if use_dual_gamma else gamma
    gamma_long = float(config.get("gamma_long", 0.995)) if use_dual_gamma else gamma
    adv_short_weight = float(config.get("adv_short_weight", 0.3)) if use_dual_gamma else 0.5
    mirror_coef = float(config.get("mirror_coef", 0.1)) if bool(config.get("use_mirror_aug", True)) else 0.0
    kickstart_coef0 = float(config.get("kickstart_coef", 0.25))
    kickstart_anneal_frac = float(config.get("kickstart_anneal_frac", 0.4))
    magnet_tau = float(config.get("magnet_tau", 0.005))
    magnet_kl_coef = float(config.get("magnet_kl_coef", 0.05))
    magnet_mode = str(config.get("magnet_mode", "ema")).strip().lower()
    magnet_reset_interval = max(1, int(config.get("magnet_reset_interval", 20)))
    oomd_coef = float(config.get("oomd_coef", 0.0))
    use_prefix_adv = bool(config.get("use_prefix_adv", False))
    use_compile = bool(config.get("use_compile", False))
    use_bf16 = bool(config.get("use_bf16", False)) and device.type == "cuda"
    num_workers = max(1, int(config.get("num_workers", 1)))
    l2_init_coef = float(config.get("l2_init_coef", 1e-4))
    critic_warmup_requested = int(config.get("critic_warmup_updates", 10))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    use_legal_masks = bool(config.get("use_legal_masks", True))
    use_domain_rand = bool(config.get("use_domain_rand", False))
    use_aux_heads = bool(config.get("use_aux_heads", True))
    use_league = bool(config.get("use_league", False))
    reward_config = config.get("reward_config")

    stage1_steps = int(config.get("stage1_steps", max(1, total_steps // 4)))
    stage2_steps = int(config.get("stage2_steps", max(1, (total_steps * 2) // 3)))
    stage1_win_threshold = float(config.get("stage1_win_threshold", 0.70))
    stage2_win_threshold = float(config.get("stage2_win_threshold", 0.60))
    eval_every_updates = max(1, int(config.get("eval_every_updates", 5)))
    eval_episodes = int(eval_episodes_override if eval_episodes_override is not None else config.get("eval_episodes", 6))
    league_snapshot_interval = max(1, int(config.get("league_snapshot_interval", 5)))
    league_exploiter_interval = max(1, int(config.get("league_exploiter_interval", 4)))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = build_model(variant=variant).to(device)
    bc_anchor: torch.nn.Module | None = None
    if init_ckpt is not None:
        state = load_local_state_dict(init_ckpt)
        model.load_state_dict(state, strict=True)
        # Frozen BC teacher for annealed kickstarting.
        bc_anchor = make_frozen_copy(model)

    # L2-Init regenerative regularisation target theta_0.
    theta0 = snapshot_params(model) if l2_init_coef > 0.0 else None
    opt_kwargs: dict[str, Any] = {"lr": lr, "betas": (0.9, 0.99), "eps": 1e-5, "weight_decay": 0.0}
    if device.type == "cuda" and use_compile:
        opt_kwargs["capturable"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)
    card_q_head: CardQHead | None = (
        CardQHead(hidden_dim=model.hidden_dim).to(device) if use_prefix_adv else None
    )
    card_q_opt: torch.optim.Optimizer | None = (
        torch.optim.AdamW(card_q_head.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-5)
        if card_q_head is not None
        else None
    )
    oomd_state: list[torch.Tensor | None] | None = [] if oomd_coef > 0.0 else None
    magnet_net: torch.nn.Module | None = None
    magnet_age = 0

    if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")  # type: ignore[assignment]
        except Exception as exc:
            print(
                f"[league] torch.compile failed ({type(exc).__name__}: {exc}); continuing eager",
                file=sys.stderr,
            )

    steps_per_update = max(1, num_envs * rollout_steps)
    total_updates = max(1, int(np.ceil(total_steps / steps_per_update)))
    critic_warmup_updates = (
        resolve_critic_warmup_updates(critic_warmup_requested, total_updates) if init_ckpt is not None else 0
    )

    use_rust_vec_env = bool(config.get("use_rust_vec_env", False))
    if use_rust_vec_env and use_league:
        raise ValueError(
            "Invalid config: use_rust_vec_env=True cannot be combined with use_league=True "
            "(RustVectorizedClashEnv uses global scripted modes rather than per-env Python league opponents)."
        )
    vec_env: Any = None
    if use_rust_vec_env:
        from sim.rust_env import RustVectorizedClashEnv, load_rust_vec_lib

        if load_rust_vec_lib() is not None:
            vec_env = RustVectorizedClashEnv(
                num_envs=num_envs,
                num_workers=num_workers,
                seed=seed,
                opponent_mode=0,
                domain_rand=use_domain_rand,
            )
            print(f"[league] using full Rust vectorized simulator ({num_envs} envs, {num_workers} threads, dr={use_domain_rand})", flush=True)
    if vec_env is None:
        vec_env = VectorizedClashEnv(
            num_envs=num_envs,
            opponent=_make_scripted_opponent("passive", seed=seed),
            reward_config=reward_config,
            domain_rand=use_domain_rand,
            seed=seed,
            auto_reset=True,
            num_workers=num_workers,
        )
    stack_mgr = FrameStackManager(num_envs=num_envs, frame_stack=frame_stack)
    reward_scaler = RunningRewardScaler() if use_reward_scaling else None
    exploiter_reward_scaler = RunningRewardScaler() if use_reward_scaling else None
    obs, _ = vec_env.reset(seed=seed)
    stack_mgr.reset_all(obs["spatial_grid"])

    league: LeagueManager | None = None
    exploiter_env: Any = None
    exploiter_stack: FrameStackManager | None = None
    exploiter_obs: dict[str, np.ndarray] | None = None
    if use_league:
        league = LeagueManager(
            variant=variant,
            frame_stack=frame_stack,
            lr=lr,
            device=device,
            seed=seed + 999,
            num_envs=num_envs,
        )
        league.add_snapshot(_unwrap_model(model))

    # Per-env opponent bookkeeping: opponents only change at episode boundaries.
    stage = 1
    env_stage = [1 for _ in range(num_envs)]
    swap_counter = [0]

    def _on_main_episode_end(env_idx: int, main_win: float) -> None:
        swap_counter[0] += 1
        opp_seed = seed + 100_003 + swap_counter[0]
        if stage == 3 and league is not None:
            league.on_episode_end(env_idx, main_win, vec_env, seed=opp_seed)
        elif env_stage[env_idx] != stage:
            vec_env.set_opponent(_stage_scripted_opponent(stage, env_idx, opp_seed), env_idx=env_idx)
        env_stage[env_idx] = stage

    exploiter_main_net: list[ClashRoyaleNet | None] = [None]

    def _on_exploiter_episode_end(env_idx: int, _win: float) -> None:
        net = exploiter_main_net[0]
        if net is not None and exploiter_env is not None:
            exploiter_env.set_opponent(
                PolicyOpponent(net, frame_stack=frame_stack, deterministic=False, device="cpu"), env_idx=env_idx
            )

    wb_run = None
    if use_wandb and any(k.startswith("WANDB_") for k in os.environ):  # wandb reads its own login from these
        try:
            import wandb  # type: ignore

            wb_run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", str(config.get("wandb_project", "clash-ai-ppo"))),
                name=os.environ.get("WANDB_NAME", run_name),
                config=config,
                reinit=True,
            )
        except Exception as exc:
            print(
                f"[league] wandb init failed ({type(exc).__name__}: {exc}); continuing without wandb",
                file=sys.stderr,
            )
            wb_run = None

    metrics_csv = out_path / "metrics.csv"
    audit_dir_cfg = audit_logs_dir if audit_logs_dir is not None else config.get("audit_logs_dir")
    audit_csv = (Path(audit_dir_cfg) / f"{_slugify(run_name)}.csv") if audit_dir_cfg else None
    if audit_csv is not None:
        audit_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["run_name", "step", "loss", "reward", "win_rate", "mean_return", "episodes"]
    best_win_rate = -1.0
    env_steps = 0
    update_idx = 0
    ep_returns_running = np.zeros(num_envs, dtype=np.float32)
    completed_returns: list[float] = []
    completed_wins: list[float] = []
    last_eval = {"win_rate": 0.0, "mean_return": 0.0, "episodes": 0.0}
    last_loss = 0.0
    last_stats: dict[str, float] = {}

    with metrics_csv.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        writer.writeheader()

        audit_handle = audit_csv.open("w", newline="", encoding="utf-8") if audit_csv is not None else None
        audit_writer = csv.DictWriter(audit_handle, fieldnames=fieldnames) if audit_handle is not None else None
        if audit_writer is not None:
            audit_writer.writeheader()

        try:
            for update_idx in range(1, total_updates + 1):
                if use_domain_rand:
                    # Dactyl-style ADR curriculum: harshness ramps with training progress.
                    vec_env.set_progress(min(1.0, float(env_steps) / float(max(1, total_steps))))
                lr_now = anneal_linear(update_idx, total_updates, lr, lr_final_frac)
                ent_now = anneal_linear(update_idx, total_updates, entropy_coef, entropy_final_frac)
                for group in optimizer.param_groups:
                    group["lr"] = lr_now
                critic_only = update_idx <= critic_warmup_updates
                kick_now = (
                    kickstart_coef_at(update_idx, total_updates, kickstart_coef0, kickstart_anneal_frac)
                    if bc_anchor is not None
                    else 0.0
                )

                rollout, obs = _collect_rollout(
                    vec_env=vec_env,
                    model=model,
                    stack_mgr=stack_mgr,
                    obs=obs,
                    rollout_steps=rollout_steps,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                    use_legal_masks=use_legal_masks,
                    device=device,
                    ep_returns_running=ep_returns_running,
                    completed_returns=completed_returns,
                    completed_wins=completed_wins,
                    gamma_short=gamma_short,
                    gamma_long=gamma_long,
                    adv_short_weight=adv_short_weight,
                    episode_end_fn=_on_main_episode_end,
                    reward_scaler=reward_scaler,
                    opp_id_fn=(
                        (lambda i: league.env_opp_id[i] if i < len(league.env_opp_id) else None)
                        if (stage == 3 and league is not None)
                        else None
                    ),
                    adv_stats_fn=league.update_adv_ema if (stage == 3 and league is not None) else None,
                )
                env_steps += steps_per_update

                ppo_stats = _ppo_update(
                    model=model,
                    optimizer=optimizer,
                    rollout=rollout,
                    ppo_epochs=ppo_epochs,
                    minibatch_size=minibatch_size,
                    clip_eps=clip_eps,
                    value_coef=value_coef,
                    entropy_coef=ent_now,
                    aux_win_coef=aux_win_coef,
                    aux_elixir_coef=aux_elixir_coef,
                    max_grad_norm=max_grad_norm,
                    use_legal_masks=use_legal_masks,
                    use_aux_heads=use_aux_heads,
                    policy_loss_type=policy_loss_type,
                    clip_eps_high=clip_eps_high,
                    dual_clip_c=dual_clip_c,
                    zone_entropy_weight=zone_entropy_weight,
                    target_kl=target_kl,
                    mirror_coef=mirror_coef,
                    bc_anchor=bc_anchor,
                    kickstart_coef=kick_now,
                    magnet=magnet_net if stage == 3 else None,
                    magnet_kl_coef=magnet_kl_coef if stage == 3 else 0.0,
                    theta0=theta0,
                    l2_init_coef=l2_init_coef,
                    critic_only=critic_only,
                    aux_belief_coef=aux_belief_coef,
                    repo_coef=repo_coef,
                    oomd_coef=oomd_coef if stage == 3 else 0.0,
                    oomd_state=oomd_state if stage == 3 else None,
                    card_q_head=card_q_head,
                    card_q_opt=card_q_opt,
                    use_bf16=use_bf16,
                )
                last_loss = ppo_stats["loss"]
                last_stats = ppo_stats
                if magnet_net is not None:
                    raw_model = _unwrap_model(model)
                    if magnet_mode == "immd":
                        # Two-timescale IMMD (Wang et al., ICLR 2025): freeze magnet for an outer epoch,
                        # then hard-reset to current policy for linear last-iterate Nash contraction.
                        magnet_age += 1
                        if magnet_age >= magnet_reset_interval:
                            magnet_net.load_state_dict(
                                {k: v.detach().clone() for k, v in raw_model.state_dict().items()},
                                strict=True,
                            )
                            magnet_age = 0
                    else:
                        ema_update_(magnet_net, raw_model, magnet_tau)

                # Stage 3 Multi-Agent League Self-Play: snapshots, live PFSP and exploiters vs Main.
                if stage == 3 and league is not None:
                    raw_model = _unwrap_model(model)
                    league.refresh_latest(raw_model)
                    if update_idx % league_snapshot_interval == 0:
                        league.add_snapshot(raw_model)
                    if update_idx % league_exploiter_interval == 0:
                        exp_idx = (update_idx // league_exploiter_interval) % len(league.exploiters)
                        frozen_main = copy.deepcopy(raw_model).to("cpu").eval()
                        for p in frozen_main.parameters():
                            p.requires_grad_(False)
                        exploiter_main_net[0] = frozen_main  # type: ignore[assignment]
                        if exploiter_env is None:
                            n_exp = max(1, min(2, num_envs))
                            exploiter_env = VectorizedClashEnv(
                                num_envs=n_exp,
                                opponent=_make_scripted_opponent("passive", seed=seed + 5000),
                                reward_config=reward_config,
                                domain_rand=False,
                                seed=seed + 5000,
                                auto_reset=True,
                            )
                            # Fresh envs: safe to assign a per-env frozen-main opponent before reset.
                            for j in range(n_exp):
                                exploiter_env.set_opponent(
                                    PolicyOpponent(
                                        exploiter_main_net[0], frame_stack=frame_stack, deterministic=False, device="cpu"
                                    ),
                                    env_idx=j,
                                )
                            exploiter_stack = FrameStackManager(exploiter_env.num_envs, frame_stack=frame_stack)
                            exploiter_obs, _ = exploiter_env.reset(seed=seed + 5000)
                            exploiter_stack.reset_all(exploiter_obs["spatial_grid"])
                        assert exploiter_stack is not None and exploiter_obs is not None
                        exp_roll, exploiter_obs = _collect_rollout(
                            vec_env=exploiter_env,
                            model=league.exploiters[exp_idx],
                            stack_mgr=exploiter_stack,
                            obs=exploiter_obs,
                            rollout_steps=max(16, rollout_steps // 2),
                            gamma=gamma,
                            gae_lambda=gae_lambda,
                            use_legal_masks=use_legal_masks,
                            device=device,
                            ep_returns_running=np.zeros(exploiter_env.num_envs, dtype=np.float32),
                            completed_returns=[],
                            completed_wins=[],
                            gamma_short=gamma_short,
                            gamma_long=gamma_long,
                            adv_short_weight=adv_short_weight,
                            episode_end_fn=_on_exploiter_episode_end,
                            reward_scaler=exploiter_reward_scaler,
                        )
                        _ppo_update(
                            model=league.exploiters[exp_idx],
                            optimizer=league.exploiter_opts[exp_idx],
                            rollout=exp_roll,
                            ppo_epochs=max(1, ppo_epochs // 2),
                            minibatch_size=minibatch_size,
                            clip_eps=clip_eps,
                            value_coef=value_coef,
                            entropy_coef=ent_now,
                            aux_win_coef=aux_win_coef,
                            aux_elixir_coef=aux_elixir_coef,
                            max_grad_norm=max_grad_norm,
                            use_legal_masks=use_legal_masks,
                            use_aux_heads=use_aux_heads,
                            policy_loss_type=policy_loss_type,
                            clip_eps_high=clip_eps_high,
                            dual_clip_c=dual_clip_c,
                            zone_entropy_weight=zone_entropy_weight,
                            target_kl=target_kl,
                            aux_belief_coef=aux_belief_coef,
                            repo_coef=repo_coef,
                        )

                # Curriculum progression across Stage 1 -> Stage 2 -> Stage 3. New opponents take
                # effect per env at that env's next episode boundary (never mid-episode).
                recent_win = float(np.mean(completed_wins[-20:])) if completed_wins else 0.0
                if stage == 1 and (env_steps >= stage1_steps or (len(completed_wins) >= 10 and recent_win >= stage1_win_threshold)):
                    stage = 2
                elif stage == 2 and use_league and (
                    env_steps >= stage2_steps or (len(completed_wins) >= 20 and recent_win >= stage2_win_threshold)
                ):
                    stage = 3
                    raw_model = _unwrap_model(model)
                    if league is not None:
                        league.seed_exploiters_from(raw_model)
                        league.add_snapshot(raw_model)
                        league.refresh_latest(raw_model)
                    # NashPG / IMMD magnet starts at the current policy.
                    magnet_net = make_frozen_copy(raw_model)
                    magnet_age = 0

                should_eval = (update_idx % eval_every_updates == 0) or (update_idx == total_updates)
                if should_eval:
                    last_eval = evaluate_policy(
                        model=_unwrap_model(model),  # type: ignore[arg-type]
                        eval_episodes=eval_episodes,
                        frame_stack=frame_stack,
                        reward_config=reward_config,
                        use_domain_rand=use_domain_rand,
                        seed=seed + update_idx * 31,
                        device=device,
                    )
                    if last_eval["win_rate"] >= best_win_rate:
                        best_win_rate = last_eval["win_rate"]
                        atomic_save_state_dict(model, out_path / "best.pt")

                atomic_save_state_dict(model, out_path / "latest.pt")

                mean_roll_rew = float(np.mean(completed_returns[-20:])) if completed_returns else float(rollout["returns"].mean().item())
                logged_episodes = int(last_eval["episodes"]) if last_eval["episodes"] > 0 else max(1, len(completed_returns))
                logged_win = last_eval["win_rate"] if last_eval["episodes"] > 0 else recent_win
                logged_ret = last_eval["mean_return"] if last_eval["episodes"] > 0 else mean_roll_rew

                row = {
                    "run_name": run_name,
                    "step": env_steps,
                    "loss": f"{last_loss:.6f}",
                    "reward": f"{mean_roll_rew:.4f}",
                    "win_rate": f"{logged_win:.4f}",
                    "mean_return": f"{logged_ret:.4f}",
                    "episodes": str(logged_episodes),
                }
                writer.writerow(row)
                mf.flush()
                if audit_writer is not None and audit_handle is not None:
                    audit_writer.writerow(row)
                    audit_handle.flush()

                if wb_run is not None:
                    wb_run.log(
                        {
                            "step": env_steps,
                            "stage": stage,
                            "train/loss": last_loss,
                            "train/pg_loss": ppo_stats["pg_loss"],
                            "train/vf_loss": ppo_stats["vf_loss"],
                            "train/entropy": ppo_stats["entropy"],
                            "train/approx_kl": ppo_stats["approx_kl"],
                            "train/clipfrac": ppo_stats["clipfrac"],
                            "train/mirror_loss": ppo_stats["mirror_loss"],
                            "train/kickstart_kl": ppo_stats["kickstart_kl"],
                            "train/kickstart_coef": kick_now,
                            "train/magnet_kl": ppo_stats["magnet_kl"],
                            "train/l2_init": ppo_stats["l2_init"],
                            "train/lr": lr_now,
                            "train/entropy_coef": ent_now,
                            "train/critic_only": float(critic_only),
                            "train/reward": mean_roll_rew,
                            "eval/win_rate": logged_win,
                            "eval/mean_return": logged_ret,
                            "episodes": logged_episodes,
                        }
                    )
        finally:
            if audit_handle is not None:
                audit_handle.close()

    atomic_save_state_dict(model, out_path / "final.pt")
    vec_env.close()
    if exploiter_env is not None:
        exploiter_env.close()
    if wb_run is not None:
        wb_run.finish()

    return {
        "run_name": run_name,
        "final_ckpt": str(out_path / "final.pt"),
        "best_ckpt": str(out_path / "best.pt"),
        "metrics_csv": str(metrics_csv),
        "audit_csv": str(audit_csv) if audit_csv is not None else None,
        "env_steps": env_steps,
        "total_updates": total_updates,
        "final_stage": stage,
        "last_loss": last_loss,
        "last_update_stats": last_stats,
        "critic_warmup_updates": critic_warmup_updates,
        "policy_loss_type": policy_loss_type,
        "win_rate": last_eval["win_rate"],
        "mean_return": last_eval["mean_return"],
        "episodes": int(last_eval["episodes"]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curriculum PPO + Multi-Agent League Self-Play trainer.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--out", required=True, help="Output directory for checkpoints and CSV metrics.")
    parser.add_argument("--init-ckpt", default=None, help="Optional local from-scratch BC warm-start .pt checkpoint.")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Override eval episode count.")
    parser.add_argument("--total-steps", type=int, default=None, help="Override total environment steps.")
    parser.add_argument("--audit-logs-dir", default=None, help="Optional directory to also write audit W&B CSV logs.")
    parser.add_argument("--device", default=None, help="Device override (cpu or cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Seed override.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed

    summary = train_ppo_league(
        config=cfg,
        out_dir=args.out,
        init_ckpt=args.init_ckpt,
        eval_episodes_override=args.eval_episodes,
        total_steps_override=args.total_steps,
        audit_logs_dir=args.audit_logs_dir,
        device_name=args.device,
        use_wandb=not args.no_wandb,
    )
    print(
        f"[ppo] done run={summary['run_name']!r} steps={summary['env_steps']} stage={summary['final_stage']} "
        f"win_rate={summary['win_rate']:.4f} mean_return={summary['mean_return']:.4f} ckpt={summary['final_ckpt']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
