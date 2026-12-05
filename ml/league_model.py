"""Compact from-scratch neural policy for PS-AI-02 Clash Royale.

Pure PyTorch layers with standard legal-action logit masking (-1e9).
Zero pretrained weights, zero external AI APIs, zero gameplay heuristics.

The ``final`` variant combines compact 2018-2026 architecture components, all trained
from blank random weights:
    - CoordConv input planes (Liu et al., NeurIPS 2018)
    - 2-stage IMPALA-style stem, KataGo global-pooling residual blocks (Wu 2019) with
      Squeeze-and-Excitation gating (Hu et al. 2018), and a weight-shared looped core
      with input recall
    - SimBa residual MLP fusion (Lee et al., ICLR 2025)
    - FiLM + AlphaStar-style spatial cross-attention pointer zone head
    - HL-Gauss symlog categorical dual-horizon critics (Farebrother et al., ICML 2024)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF_MASK = -1e9
SINGLE_FRAME_CHANNELS = 14
FRAME_STACK = 4
STACKED_CHANNELS = SINGLE_FRAME_CHANNELS * FRAME_STACK  # 56
SPATIAL_HEIGHT = 16
SPATIAL_WIDTH = 12
TACTICAL_ROWS = 8
TACTICAL_COLS = 12
NUM_ZONES = TACTICAL_ROWS * TACTICAL_COLS  # 96
GLOBAL_DIM = 20
NUM_CARD_CHOICES = 5
NUM_DECK_CARDS = 8
EMPTY_CARD_TOKEN = NUM_DECK_CARDS  # 8
WAIT_CARD_TOKEN = NUM_DECK_CARDS + 1  # 9
CARD_VOCAB_SIZE = NUM_DECK_CARDS + 2  # 10

_DECK_CACHE: dict[str, Any] | None = None


def _load_deck_meta() -> dict[str, Any]:
    """Load card names and spell flags from the frozen state schema."""
    global _DECK_CACHE
    if _DECK_CACHE is None:
        schema_path = Path(__file__).resolve().parents[1] / "contracts" / "state_schema.json"
        payload = json.loads(schema_path.read_text(encoding="utf-8"))
        cards = payload["deck_config"]["cards"]
        _DECK_CACHE = {
            "name_by_id": {int(c["id"]): str(c["name"]) for c in cards},
            "is_spell_by_id": {int(c["id"]): bool(c["is_spell"]) for c in cards},
            "cost_by_id": {int(c["id"]): float(c["cost"]) for c in cards},
            "schema_version": str(payload.get("version", "1.0.0")),
        }
    return _DECK_CACHE


def is_card_spell(card_id: int) -> bool:
    """Return whether a schema card id is a spell (can target any tile)."""
    return _load_deck_meta()["is_spell_by_id"].get(int(card_id), False)


def card_name_from_id(card_id: int) -> str | None:
    """Return canonical schema card name for a deck card id."""
    return _load_deck_meta()["name_by_id"].get(int(card_id))


def infer_legal_card_mask(global_vector: torch.Tensor) -> torch.Tensor:
    """Derive [B, 5] legal card mask from elixir and hand costs in global_vector."""
    elixir = global_vector[:, 0:1]
    hand_ids = global_vector[:, 4:8]
    hand_costs = global_vector[:, 8:12]
    playable = (hand_ids >= 0.0) & (hand_costs <= elixir + 1e-4)
    wait_col = torch.ones((global_vector.shape[0], 1), dtype=torch.bool, device=global_vector.device)
    return torch.cat([wait_col, playable], dim=1)


def infer_legal_tile_mask(spatial: torch.Tensor) -> torch.Tensor:
    """Derive [B, 8, 12] troop placement mask from channel 13 of latest frame."""
    # Latest frame occupies the last 14 channels when stacked (or all 14 for single frame).
    placement = spatial[:, -1, :, :]  # [B, 16, 12]
    bsz = placement.shape[0]
    paired = placement.reshape(bsz, TACTICAL_ROWS, 2, TACTICAL_COLS)
    return (paired.amin(dim=2) > 0.5)


def apply_legal_masks(
    card_logits: torch.Tensor,
    zone_logits: torch.Tensor,
    legal_card_mask: torch.Tensor | np.ndarray | None = None,
    legal_tile_mask: torch.Tensor | np.ndarray | None = None,
    is_spell_mask: torch.Tensor | np.ndarray | bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask illegal card slots and non-spell troop tiles with -1e9.

    Supports both unbatched ([5], [96]) and batched ([B, 5], [B, 96]) tensors.
    """
    squeeze_card = card_logits.ndim == 1
    squeeze_zone = zone_logits.ndim == 1
    c_logits = card_logits.unsqueeze(0) if squeeze_card else card_logits
    z_logits = zone_logits.unsqueeze(0) if squeeze_zone else zone_logits
    bsz = c_logits.shape[0]
    device = c_logits.device
    c_mask_fill = max(NEG_INF_MASK, float(torch.finfo(c_logits.dtype).min))

    if legal_card_mask is not None:
        cm = torch.as_tensor(legal_card_mask, device=device)
        if cm.ndim == 1:
            cm = cm.unsqueeze(0).expand(bsz, -1)
        cm_bool = cm.to(torch.bool).clone()
        # Slot 0 (wait_noop) is always legal per state_schema.json.
        cm_bool[:, 0] = True
        c_logits = c_logits.masked_fill(~cm_bool, c_mask_fill)

    if legal_tile_mask is not None:
        tm = torch.as_tensor(legal_tile_mask, device=device)
        if tm.ndim == 2 and tm.shape == (TACTICAL_ROWS, TACTICAL_COLS):
            tm = tm.reshape(1, NUM_ZONES).expand(bsz, -1)
        elif tm.ndim == 3 and tm.shape[1:] == (TACTICAL_ROWS, TACTICAL_COLS):
            tm = tm.reshape(bsz, NUM_ZONES)
        elif tm.ndim == 1 and tm.shape[0] == NUM_ZONES:
            tm = tm.unsqueeze(0).expand(bsz, -1)
        tm_bool = tm.to(torch.bool)

        if is_spell_mask is not None:
            if isinstance(is_spell_mask, bool):
                effective_tile = torch.ones_like(tm_bool) if is_spell_mask else tm_bool
            else:
                sm = torch.as_tensor(is_spell_mask, device=device, dtype=torch.bool)
                if sm.ndim == 0:
                    spell_bool = sm.reshape(1, 1).expand(bsz, 1)
                elif sm.ndim == 1:
                    spell_bool = sm.unsqueeze(1)
                else:
                    spell_bool = sm
                effective_tile = tm_bool | spell_bool
        else:
            effective_tile = tm_bool

        # Guard against all-zero tile mask so softmax never produces NaN.
        any_valid = effective_tile.any(dim=1, keepdim=True)
        effective_tile = effective_tile | ~any_valid
        z_mask_fill = max(NEG_INF_MASK, float(torch.finfo(z_logits.dtype).min))
        z_logits = z_logits.masked_fill(~effective_tile, z_mask_fill)

    if squeeze_card:
        c_logits = c_logits.squeeze(0)
    if squeeze_zone:
        z_logits = z_logits.squeeze(0)
    return c_logits, z_logits

# ---------------------------------------------------------------------------
# HL-Gauss categorical value helpers (Farebrother et al., ICML 2024) in symlog space.
# ---------------------------------------------------------------------------

VALUE_NUM_BINS = 51
VALUE_SYMLOG_MIN = -5.0  # symexp(5) ~= 147, comfortably above any episodic return scale here
VALUE_SYMLOG_MAX = 5.0
HL_GAUSS_SIGMA_RATIO = 0.75  # sigma / bin_width recommended by Farebrother et al. (2024)
VALUE_SHORT_WEIGHT = 0.3
VALUE_LONG_WEIGHT = 0.7
TOWER_DELTA_DIM = 2  # (ally tower HP delta, enemy tower HP delta)

# Static arena geometry for CoordConv features: river at y = 8.0 on the 16-row grid,
# bridges centred at x = 2.5 and x = 9.5 on the 12-column grid (see sim/league_env.py).
_RIVER_Y = 8.0
_LANE_CROSSING_XS = (2.5, 9.5)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric log transform sign(x) * log(1 + |x|) (Hafner et al., DreamerV3)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * torch.expm1(torch.abs(x))


def hl_gauss_probs(targets: torch.Tensor, bin_edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """Histogram-Loss Gaussian target distribution over bins.

    Args:
        targets: scalar targets of any shape ``[...]``, already in bin space (e.g. symlog returns).
        bin_edges: ``[K + 1]`` monotonically increasing bin edges.
        sigma: Gaussian smoothing width in bin-space units.

    Returns:
        ``[..., K]`` probabilities: the Gaussian mass in each bin, renormalised to the support.
    """
    edges = bin_edges.to(dtype=targets.dtype, device=targets.device)
    t = targets.clamp(float(edges[0]), float(edges[-1])).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges - t) / (float(sigma) * math.sqrt(2.0))))
    mass = cdf[..., 1:] - cdf[..., :-1]
    total = (cdf[..., -1:] - cdf[..., :1]).clamp_min(1e-8)
    return mass / total


def hl_gauss_decode(logits: torch.Tensor, bin_centers: torch.Tensor) -> torch.Tensor:
    """Decode ``[..., K]`` bin logits to the expected bin-space scalar ``[...]``."""
    centers = bin_centers.to(dtype=logits.dtype, device=logits.device)
    return (F.softmax(logits, dim=-1) * centers).sum(dim=-1)


def _make_spatial_coords() -> torch.Tensor:
    """[1, 6, 16, 12] CoordConv planes: y, x, |x|, |y|, dist to left / right lane crossing."""
    rows = torch.arange(SPATIAL_HEIGHT, dtype=torch.float32) + 0.5
    cols = torch.arange(SPATIAL_WIDTH, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    y_norm = 2.0 * yy / SPATIAL_HEIGHT - 1.0
    x_norm = 2.0 * xx / SPATIAL_WIDTH - 1.0
    river_y_norm = 2.0 * _RIVER_Y / SPATIAL_HEIGHT - 1.0
    left_x_norm = 2.0 * _LANE_CROSSING_XS[0] / SPATIAL_WIDTH - 1.0
    right_x_norm = 2.0 * _LANE_CROSSING_XS[1] / SPATIAL_WIDTH - 1.0
    dist_left = torch.sqrt((x_norm - left_x_norm) ** 2 + (y_norm - river_y_norm) ** 2)
    dist_right = torch.sqrt((x_norm - right_x_norm) ** 2 + (y_norm - river_y_norm) ** 2)
    planes = torch.stack([y_norm, x_norm, x_norm.abs(), y_norm.abs(), dist_left, dist_right], dim=0)
    return planes.unsqueeze(0).contiguous()


def _make_tactical_coords() -> torch.Tensor:
    """[1, 2, 8, 12] CoordConv planes (y_norm, x_norm) for the tactical zone decoder."""
    rows = torch.arange(TACTICAL_ROWS, dtype=torch.float32) + 0.5
    cols = torch.arange(TACTICAL_COLS, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    y_norm = 2.0 * yy / TACTICAL_ROWS - 1.0
    x_norm = 2.0 * xx / TACTICAL_COLS - 1.0
    return torch.stack([y_norm, x_norm], dim=0).unsqueeze(0).contiguous()


class _ResidualBlock(nn.Module):
    """Lightweight pre-groupnorm residual convolution block (legacy spatial_cnn)."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + x)


class GlobalPoolSEResBlock(nn.Module):
    """Residual block with KataGo global-pooling bias (Wu 2019) and Squeeze-and-Excitation (Hu et al. 2018).

    conv3x3 -> GN -> SiLU -> (+ Linear([mean, max] pool) channel bias) -> conv3x3 -> GN -> SE gate -> +x -> SiLU
    """

    def __init__(self, channels: int, groups: int = 8, se_reduction: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.gpool_proj = nn.Linear(2 * channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        squeezed = max(8, channels // se_reduction)
        self.se = nn.Sequential(
            nn.Linear(channels, squeezed),
            nn.SiLU(inplace=True),
            nn.Linear(squeezed, channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        pooled = torch.cat([out.mean(dim=(2, 3)), out.amax(dim=(2, 3))], dim=1)
        out = out + self.gpool_proj(pooled)[:, :, None, None]
        out = self.norm2(self.conv2(out))
        gate = torch.sigmoid(self.se(out.mean(dim=(2, 3))))
        out = out * gate[:, :, None, None]
        return self.act(out + x)


class SimBaBlock(nn.Module):
    """SimBa pre-LayerNorm residual feedforward block (Lee et al., ICLR 2025): x + W2(SiLU(W1(LN(x))))."""

    def __init__(self, dim: int, expansion: int = 2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim * expansion, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class DualGammaCategoricalCritic(nn.Module):
    """Two HL-Gauss 51-bin symlog categorical critics (short and long horizon).

    Calling the module on ``ctx [B, H]`` returns the blended scalar value ``[B, 1]``
    (``0.3 * v_short + 0.7 * v_long``), so legacy callers using ``model.value_head(ctx)``
    keep working unchanged.
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int = 64,
        num_bins: int = VALUE_NUM_BINS,
        vmin: float = VALUE_SYMLOG_MIN,
        vmax: float = VALUE_SYMLOG_MAX,
        short_weight: float = VALUE_SHORT_WEIGHT,
        long_weight: float = VALUE_LONG_WEIGHT,
    ) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.short_weight = float(short_weight)
        self.long_weight = float(long_weight)
        self.short = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, num_bins))
        self.long = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, num_bins))
        edges = torch.linspace(vmin, vmax, num_bins + 1, dtype=torch.float32)
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", 0.5 * (edges[1:] + edges[:-1]), persistent=False)
        self.sigma = HL_GAUSS_SIGMA_RATIO * float(vmax - vmin) / num_bins

    def logits(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(short_logits [B, K], long_logits [B, K])``."""
        return self.short(ctx), self.long(ctx)

    def decode(
        self, short_logits: torch.Tensor, long_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(v_short [B, 1], v_long [B, 1], blended value [B, 1])`` in return space."""
        v_short = symexp(hl_gauss_decode(short_logits, self.bin_centers)).unsqueeze(-1)
        v_long = symexp(hl_gauss_decode(long_logits, self.bin_centers)).unsqueeze(-1)
        value = self.short_weight * v_short + self.long_weight * v_long
        return v_short, v_long, value

    def target_probs(self, returns: torch.Tensor) -> torch.Tensor:
        """HL-Gauss target distribution ``[..., K]`` for raw (return-space) targets ``[...]``."""
        return hl_gauss_probs(symlog(returns), self.bin_edges, self.sigma)

    def loss(self, logits: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        """Mean HL-Gauss cross-entropy between ``logits [B, K]`` and raw returns ``[B]``."""
        target = self.target_probs(returns.reshape(-1).to(logits.dtype))
        return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        short_logits, long_logits = self.logits(ctx)
        return self.decode(short_logits, long_logits)[2]


class ClashRoyaleNet(nn.Module):
    """Factored spatial-temporal policy and value network for Clash Royale.

    Variants:
        - "final": CoordConv + 2-stage IMPALA stem (16x12 -> 8x12) + KataGo global-pool / SE
          residual blocks + global FiLM + weight-shared looped core with input recall
          + SimBa residual fusion + FiLM/cross-attention-pointer zone head
          + HL-Gauss dual-gamma categorical critics + win / enemy-elixir / tower-delta aux heads.
        - "spatial_cnn": ResNet-CNN + Global MLP without GRU or FiLM conditioning (legacy, unchanged).
        - "sparse_mlp": Flat MLP baseline without spatial convolutions or GRU (legacy, unchanged).
    """

    def __init__(
        self,
        variant: str = "final",
        hidden_dim: int = 256,
        card_emb_dim: int = 32,
        spatial_channels: int = 48,
        *,
        final_channels: int = 96,
        stem_channels: int = 64,
        core_loops: int = 3,
        simba_blocks: int = 2,
        simba_expansion: int = 2,
        pointer_dim: int = 64,
        use_gru: bool | None = None,
        wait_bias_init: float = 1.0,
    ) -> None:
        super().__init__()
        norm_variant = variant.strip().lower()
        if norm_variant in {"final", "league_final", "domain_rand"}:
            norm_variant = "final"
        elif norm_variant in {"spatial_cnn", "masked_cnn"}:
            norm_variant = "spatial_cnn"
        elif norm_variant == "sparse_mlp":
            norm_variant = "sparse_mlp"
        else:
            raise ValueError(f"Unknown model variant: {variant!r}")

        self.variant = norm_variant
        self.is_frontier = norm_variant == "final"
        self.hidden_dim = hidden_dim
        self.card_emb_dim = card_emb_dim
        self.spatial_channels = final_channels if self.is_frontier else spatial_channels
        self.use_gru = bool(use_gru) if use_gru is not None else False
        self.use_film = self.is_frontier
        self.use_cnn = norm_variant in {"final", "spatial_cnn"}
        self.use_pointer = self.is_frontier
        self.core_loops = int(core_loops)
        self.pointer_dim = int(pointer_dim)
        self.wait_bias_init = float(wait_bias_init)

        # Shared card and slot embeddings (read from global_vector slots 4..7 and 12).
        self.card_embedding = nn.Embedding(CARD_VOCAB_SIZE, card_emb_dim)
        self.slot_embedding = nn.Embedding(NUM_CARD_CHOICES, card_emb_dim)
        self.register_buffer(
            "_wait_token",
            torch.full((1, 1), WAIT_CARD_TOKEN, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_slot_indices",
            torch.arange(NUM_CARD_CHOICES, dtype=torch.long),
            persistent=False,
        )

        global_in_dim = GLOBAL_DIM + 5 * card_emb_dim
        self.global_mlp = nn.Sequential(
            nn.Linear(global_in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
        )

        if self.is_frontier:
            c = final_channels
            self.spatial_c2 = c
            # CoordConv planes (Liu et al., NeurIPS 2018); non-persistent so checkpoints stay weights-only.
            self.register_buffer("coord_spatial", _make_spatial_coords(), persistent=False)
            self.register_buffer("coord_tactical", _make_tactical_coords(), persistent=False)
            coord_in = STACKED_CHANNELS + self.coord_spatial.shape[1]  # 62
            # 2-stage IMPALA-style stem: full-res 16x12 conv, then stride (2, 1) onto the 8x12 tactical grid.
            self.stem = nn.Sequential(
                nn.Conv2d(coord_in, stem_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, stem_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(stem_channels, c, kernel_size=3, stride=(2, 1), padding=1, bias=False),
                nn.GroupNorm(8, c),
                nn.SiLU(inplace=True),
            )
            self.blocks = nn.ModuleList([GlobalPoolSEResBlock(c), GlobalPoolSEResBlock(c)])
            # Mid-trunk global FiLM conditioned on the scalar/card features.
            self.mid_film = nn.Linear(192, 2 * c)
            # Weight-shared looped core with input recall: h <- h + alpha * core(h + e).
            self.core = GlobalPoolSEResBlock(c)
            self.core_alpha = nn.Parameter(torch.tensor(0.5))
            self.spatial_pool_proj = nn.Sequential(
                nn.Linear(c * 2, 192),
                nn.LayerNorm(192),
                nn.SiLU(inplace=True),
            )
            fusion_in_dim = 192 + 192
        elif self.use_cnn:
            c = spatial_channels
            self.spatial_c2 = c
            # Stride (2, 1) stem maps the 16x12 arena grid directly onto the 8x12 tactical grid.
            self.stem = nn.Sequential(
                nn.Conv2d(STACKED_CHANNELS, c, kernel_size=3, stride=(2, 1), padding=1, bias=False),
                nn.GroupNorm(8, c),
                nn.SiLU(inplace=True),
            )
            self.res1 = _ResidualBlock(c, groups=8)
            self.res2 = _ResidualBlock(c, groups=8)
            self.spatial_pool_proj = nn.Sequential(
                nn.Linear(c * 2, 192),
                nn.LayerNorm(192),
                nn.SiLU(inplace=True),
            )
            fusion_in_dim = 192 + 192
        else:
            # Sparse MLP baseline pools the 16x12 grid to 4x3 before flattening.
            self.spatial_c2 = 0
            self.mlp_pool = nn.AvgPool2d(kernel_size=(4, 4), stride=(4, 4))
            pooled_dim = STACKED_CHANNELS * 4 * 3  # 672
            self.spatial_mlp = nn.Sequential(
                nn.Linear(pooled_dim, 384),
                nn.LayerNorm(384),
                nn.SiLU(inplace=True),
                nn.Linear(384, 192),
                nn.LayerNorm(192),
                nn.SiLU(inplace=True),
            )
            fusion_in_dim = 192 + 192

        if self.is_frontier:
            # SimBa: linear embedding -> pre-LN residual MLP blocks -> post-LayerNorm.
            self.fusion = nn.Linear(fusion_in_dim, hidden_dim)
            self.simba = nn.ModuleList([SimBaBlock(hidden_dim, simba_expansion) for _ in range(simba_blocks)])
            self.post_norm = nn.LayerNorm(hidden_dim)
        else:
            self.fusion = nn.Sequential(
                nn.Linear(fusion_in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(inplace=True),
            )
            self.simba = None
            self.post_norm = None

        self.gru = nn.GRUCell(hidden_dim, hidden_dim) if self.use_gru else None

        # Head 1: card choice (0=wait, 1..4=hand slots 0..3).
        self.card_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, NUM_CARD_CHOICES),
        )

        # Head 2: tactical 8x12 spatial zone head.
        if self.use_cnn:
            if self.use_film:
                self.film_gen = nn.Sequential(
                    nn.Linear(hidden_dim + card_emb_dim, 192),
                    nn.SiLU(inplace=True),
                    nn.Linear(192, self.spatial_c2 * 2),
                )
            else:
                self.film_gen = None
                self.ctx_to_spatial = nn.Linear(hidden_dim, self.spatial_c2)
            zone_in = self.spatial_c2 + (self.coord_tactical.shape[1] if self.is_frontier else 0)
            self.zone_decoder = nn.Sequential(
                nn.Conv2d(zone_in, 32, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 1, kernel_size=1),
            )
            if self.use_pointer:
                # AlphaStar-style spatial cross-attention pointer: logits += <K(x, y), Q(ctx, card)> / sqrt(d).
                self.pointer_key = nn.Conv2d(self.spatial_c2, self.pointer_dim, kernel_size=1)
                self.pointer_query = nn.Linear(hidden_dim + card_emb_dim, self.pointer_dim)
        else:
            self.film_gen = None
            self.zone_head = nn.Sequential(
                nn.Linear(hidden_dim + card_emb_dim, 192),
                nn.SiLU(inplace=True),
                nn.Linear(192, NUM_ZONES),
            )

        # Auxiliary heads (win probability + enemy elixir estimate) and PPO value critic.
        self.win_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.enemy_elixir_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        if self.is_frontier:
            self.value_head = DualGammaCategoricalCritic(hidden_dim)
            self.tower_delta_head = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, TOWER_DELTA_DIM),
            )
        else:
            self.value_head = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
            )
            self.tower_delta_head = None

        # Ataraxos supervised opponent-hand belief head (training-only aux; never run in select_action).
        self.opp_hand_belief_head = (
            nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, NUM_DECK_CARDS))
            if self.is_frontier
            else None
        )

        self._running_hidden: torch.Tensor | None = None
        self._init_parameters()

    # -- critic accessors -------------------------------------------------------------------------

    @property
    def value_short_head(self) -> nn.Module | None:
        """Short-horizon 51-bin categorical critic (``final`` variant only)."""
        return self.value_head.short if isinstance(self.value_head, DualGammaCategoricalCritic) else None

    @property
    def value_long_head(self) -> nn.Module | None:
        """Long-horizon 51-bin categorical critic (``final`` variant only)."""
        return self.value_head.long if isinstance(self.value_head, DualGammaCategoricalCritic) else None

    # -- initialisation ---------------------------------------------------------------------------

    def _init_parameters(self) -> None:
        """Initialize weights randomly from scratch (no pretrained weights)."""
        if self.is_frontier:
            self._init_frontier()
            return
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.05)

    @staticmethod
    def _ortho(layer: nn.Module, gain: float) -> None:
        nn.init.orthogonal_(layer.weight, gain=gain)
        if getattr(layer, "bias", None) is not None:
            nn.init.zeros_(layer.bias)

    def _init_frontier(self) -> None:
        """CleanRL / KataCR orthogonal init: sqrt(2) hidden, 0.01 policy outputs, 1.0 critics."""
        hidden_gain = math.sqrt(2.0)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self._ortho(module, hidden_gain)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.05)
        # Policy outputs start near-uniform.
        self._ortho(self.card_head[-1], 0.01)
        self._ortho(self.zone_decoder[-1], 0.01)
        self._ortho(self.pointer_query, 0.01)
        # FiLM generators start near identity modulation.
        self._ortho(self.film_gen[-1], 0.01)
        self._ortho(self.mid_film, 0.01)
        # Critics and auxiliary regressors.
        assert isinstance(self.value_head, DualGammaCategoricalCritic)
        self._ortho(self.value_head.short[-1], 1.0)
        self._ortho(self.value_head.long[-1], 1.0)
        self._ortho(self.win_head[-1], 1.0)
        self._ortho(self.enemy_elixir_head[-1], 1.0)
        assert self.tower_delta_head is not None
        self._ortho(self.tower_delta_head[-1], 1.0)
        assert self.opp_hand_belief_head is not None
        self._ortho(self.opp_hand_belief_head[-1], 0.01)
        # Wait-slot prior: positive initial bias on slot 0 (wait_noop).
        with torch.no_grad():
            self.card_head[-1].bias[0] = self.wait_bias_init

    def reset_hidden(self) -> None:
        """Clear internal recurrent hidden state between episodes."""
        self._running_hidden = None

    @staticmethod
    def _adapt_spatial(spatial: torch.Tensor) -> torch.Tensor:
        """Accept [B, 14, 16, 12] or [B, 56, 16, 12] (and 2/3-frame stacks) cleanly."""
        if spatial.ndim != 4:
            raise ValueError(f"Expected 4D spatial tensor [B, C, 16, 12], got {tuple(spatial.shape)}")
        channels = spatial.shape[1]
        if channels == STACKED_CHANNELS:
            return spatial
        if channels == SINGLE_FRAME_CHANNELS:
            return spatial.repeat(1, FRAME_STACK, 1, 1)
        if channels % SINGLE_FRAME_CHANNELS == 0 and 0 < channels < STACKED_CHANNELS:
            missing = (STACKED_CHANNELS - channels) // SINGLE_FRAME_CHANNELS
            oldest = spatial[:, :SINGLE_FRAME_CHANNELS, :, :].repeat(1, missing, 1, 1)
            return torch.cat([oldest, spatial], dim=1)
        raise ValueError(
            f"Unsupported spatial channel count {channels}; expected {SINGLE_FRAME_CHANNELS} or {STACKED_CHANNELS}"
        )

    def _encode_cards(self, global_vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed hand cards, next card, and action-slot conditioning tokens."""
        bsz = global_vector.shape[0]

        raw_hand = torch.round(global_vector[:, 4:8]).to(torch.long)
        valid_hand = (raw_hand >= 0) & (raw_hand < NUM_DECK_CARDS)
        hand_tokens = torch.where(valid_hand, raw_hand.clamp(0, NUM_DECK_CARDS - 1), torch.full_like(raw_hand, EMPTY_CARD_TOKEN))

        raw_next = torch.round(global_vector[:, 12]).to(torch.long)
        valid_next = (raw_next >= 0) & (raw_next < NUM_DECK_CARDS)
        next_token = torch.where(valid_next, raw_next.clamp(0, NUM_DECK_CARDS - 1), torch.full_like(raw_next, EMPTY_CARD_TOKEN))

        hand_embs = self.card_embedding(hand_tokens)  # [B, 4, D]
        next_emb = self.card_embedding(next_token)  # [B, D]

        wait_emb = self.card_embedding(self._wait_token).expand(bsz, -1, -1)  # [B, 1, D]
        slot_pos = self.slot_embedding(self._slot_indices).unsqueeze(0)  # [1, 5, D]
        slot_embs = torch.cat([wait_emb, hand_embs], dim=1) + slot_pos  # [B, 5, D]
        return hand_embs, next_emb, slot_embs

    def _frontier_trunk(
        self,
        sp: torch.Tensor,
        g_feat: torch.Tensor,
        early_exit_kl: float | None = None,
    ) -> tuple[torch.Tensor, int]:
        """CoordConv + IMPALA stem + GlobalPool/SE blocks + FiLM + looped core -> ([B, C, 8, 12], loops).

        With ``early_exit_kl`` set (eval mode only, ``core_loops > 1``) the loop halts once
        ``KL(p_{l-1} || p_l)`` of the pooled card distribution drops below the threshold.
        """
        bsz = sp.shape[0]
        x = torch.cat([sp, self.coord_spatial.expand(bsz, -1, -1, -1)], dim=1)
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        gamma, beta = self.mid_film(g_feat).chunk(2, dim=1)
        x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        recall = x
        h = x
        halting = early_exit_kl is not None and not self.training and self.core_loops > 1
        prev_probs: torch.Tensor | None = None
        executed = 0
        for l in range(self.core_loops):
            h = h + self.core_alpha * self.core(h + recall)
            executed = l + 1
            if halting and l < self.core_loops - 1:
                sp_feat = self.spatial_pool_proj(torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1))
                probs = F.softmax(self.card_head(self._fuse_features(sp_feat, g_feat)), dim=-1)
                if prev_probs is not None:
                    kl = (prev_probs * (torch.log(prev_probs + 1e-8) - torch.log(probs + 1e-8))).sum(dim=-1).mean()
                    if float(kl) < float(early_exit_kl):
                        break
                prev_probs = probs
        return h, executed

    def _fuse_features(self, sp_feat: torch.Tensor, g_feat: torch.Tensor) -> torch.Tensor:
        """Fusion -> SimBa blocks -> post-norm; shared by encode() and the looped-core early-exit probe."""
        fused = self.fusion(torch.cat([sp_feat, g_feat], dim=1))
        if self.simba is not None:
            for block in self.simba:
                fused = block(fused)
            fused = self.post_norm(fused)
        return fused

    def encode(
        self,
        spatial: torch.Tensor,
        global_vector: torch.Tensor,
        hidden: torch.Tensor | None = None,
        early_exit_kl: float | None = None,
    ) -> dict[str, Any]:
        """Run shared encoder backbone and return intermediate representations.

        ``hidden`` is accepted for API compatibility; without a GRU it is ignored and
        the returned ``"hidden"`` entry is ``None``.
        """
        sp = self._adapt_spatial(spatial)
        bsz = sp.shape[0]

        hand_embs, next_emb, slot_embs = self._encode_cards(global_vector)
        g_in = torch.cat(
            [global_vector, hand_embs.reshape(bsz, -1), next_emb],
            dim=1,
        )
        g_feat = self.global_mlp(g_in)

        loops_executed = 0
        if self.is_frontier:
            spatial_map, loops_executed = self._frontier_trunk(sp, g_feat, early_exit_kl)  # [B, 96, 8, 12]
            avg_pool = spatial_map.mean(dim=(2, 3))
            max_pool = spatial_map.amax(dim=(2, 3))
            sp_feat = self.spatial_pool_proj(torch.cat([avg_pool, max_pool], dim=1))
        elif self.use_cnn:
            x = self.stem(sp)
            x = self.res1(x)
            spatial_map = self.res2(x)  # [B, C, 8, 12]
            avg_pool = spatial_map.mean(dim=(2, 3))
            max_pool = spatial_map.amax(dim=(2, 3))
            sp_feat = self.spatial_pool_proj(torch.cat([avg_pool, max_pool], dim=1))
        else:
            spatial_map = None
            pooled = self.mlp_pool(sp).reshape(bsz, -1)
            sp_feat = self.spatial_mlp(pooled)

        fused = self._fuse_features(sp_feat, g_feat)

        if self.gru is not None:
            h_prev = fused.new_zeros((bsz, self.hidden_dim)) if hidden is None else hidden
            next_hidden = self.gru(fused, h_prev)
            ctx = fused + next_hidden
        else:
            next_hidden = None
            ctx = fused

        card_logits = self.card_head(ctx)
        return {
            "ctx": ctx,
            "spatial_map": spatial_map,
            "slot_embs": slot_embs,
            "card_logits": card_logits,
            "hidden": next_hidden,
            "loops_executed": loops_executed,
        }

    def decode_zone_logits(
        self,
        encoded: Mapping[str, torch.Tensor | None],
        card_choice: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute [B, 96] zone logits conditioned on card_choice (or soft card mixture)."""
        ctx = encoded["ctx"]
        slot_embs = encoded["slot_embs"]
        card_logits = encoded["card_logits"]
        spatial_map = encoded["spatial_map"]
        assert ctx is not None and slot_embs is not None and card_logits is not None

        bsz = ctx.shape[0]
        if card_choice is not None:
            idx = card_choice.to(torch.long).reshape(-1).clamp(0, NUM_CARD_CHOICES - 1)
            batch_idx = torch.arange(bsz, device=ctx.device)
            cond = slot_embs[batch_idx, idx]  # [B, D]
        else:
            probs = F.softmax(card_logits, dim=-1)
            cond = torch.einsum("bs,bsd->bd", probs, slot_embs)

        if self.use_cnn:
            assert spatial_map is not None
            if self.film_gen is not None:
                ctx_cond = torch.cat([ctx, cond], dim=1)
                gamma, beta = self.film_gen(ctx_cond).chunk(2, dim=1)
                modulated = spatial_map * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
            else:
                ctx_cond = None
                bias = self.ctx_to_spatial(ctx)[:, :, None, None]
                modulated = spatial_map + bias

            if self.is_frontier:
                modulated = torch.cat([modulated, self.coord_tactical.expand(bsz, -1, -1, -1)], dim=1)
            zone_map = self.zone_decoder(modulated)  # [B, 1, 8, 12]

            if self.use_pointer:
                assert ctx_cond is not None
                keys = self.pointer_key(spatial_map)  # [B, P, 8, 12]
                query = self.pointer_query(ctx_cond)  # [B, P]
                scale = math.sqrt(float(self.pointer_dim))  # 8.0 for P = 64
                zone_map = zone_map + (keys * query[:, :, None, None]).sum(dim=1, keepdim=True) / scale
            return zone_map.reshape(bsz, NUM_ZONES)

        return self.zone_head(torch.cat([ctx, cond], dim=1))

    def forward(
        self,
        spatial: torch.Tensor,
        global_vector: torch.Tensor,
        card_choice: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass conforming to contracts/state_schema.json and audit/verify_submission.py."""
        encoded = self.encode(spatial, global_vector, hidden=hidden)
        ctx = encoded["ctx"]
        card_logits = encoded["card_logits"]
        assert ctx is not None and card_logits is not None

        zone_logits = self.decode_zone_logits(encoded, card_choice=card_choice)
        win_logit = self.win_head(ctx)
        enemy_elixir = 10.0 * torch.sigmoid(self.enemy_elixir_head(ctx))

        out: dict[str, torch.Tensor] = {
            "card_logits": card_logits,
            "zone_logits": zone_logits,
            "win_logit": win_logit,
            "enemy_elixir": enemy_elixir,
        }
        if self.opp_hand_belief_head is not None:
            out["opp_hand_logits"] = self.opp_hand_belief_head(ctx)
        if isinstance(self.value_head, DualGammaCategoricalCritic):
            short_logits, long_logits = self.value_head.logits(ctx)
            _, _, value = self.value_head.decode(short_logits, long_logits)
            out["value_short_logits"] = short_logits
            out["value_long_logits"] = long_logits
            out["value"] = value
        else:
            out["value"] = self.value_head(ctx)
        if self.tower_delta_head is not None:
            out["tower_delta"] = self.tower_delta_head(ctx)
        if encoded["hidden"] is not None:
            out["hidden"] = encoded["hidden"]
        return out

    @torch.inference_mode()
    def select_action(
        self,
        obs: Mapping[str, Any],
        deterministic: bool = False,
        hidden: torch.Tensor | None = None,
        use_internal_hidden: bool = False,
        early_exit_kl: float | None = None,
    ) -> dict[str, Any]:
        """Select a legal canonical action and telemetry dict from an observation."""
        t0 = time.perf_counter()
        device = next(self.parameters()).device

        raw_spatial = obs["spatial_grid"] if "spatial_grid" in obs else obs["spatial"]
        raw_global = obs["global_vector"] if "global_vector" in obs else obs["glob"]

        spatial = torch.as_tensor(raw_spatial, dtype=torch.float32, device=device)
        if spatial.ndim == 3:
            spatial = spatial.unsqueeze(0)
        global_vec = torch.as_tensor(raw_global, dtype=torch.float32, device=device)
        if global_vec.ndim == 1:
            global_vec = global_vec.unsqueeze(0)

        if "legal_card_mask" in obs:
            card_mask = torch.as_tensor(obs["legal_card_mask"], dtype=torch.bool, device=device)
        elif "card_mask" in obs:
            card_mask = torch.as_tensor(obs["card_mask"], dtype=torch.bool, device=device)
        else:
            card_mask = infer_legal_card_mask(global_vec).squeeze(0)
        if card_mask.ndim == 1:
            card_mask = card_mask.unsqueeze(0)

        if "legal_tile_mask" in obs:
            tile_mask = torch.as_tensor(obs["legal_tile_mask"], dtype=torch.bool, device=device)
        elif "tile_mask" in obs:
            tile_mask = torch.as_tensor(obs["tile_mask"], dtype=torch.bool, device=device)
        else:
            tile_mask = infer_legal_tile_mask(spatial).squeeze(0)
        if tile_mask.ndim == 2:
            tile_mask = tile_mask.unsqueeze(0)
        elif tile_mask.ndim == 1:
            tile_mask = tile_mask.reshape(1, TACTICAL_ROWS, TACTICAL_COLS)

        h_in = self._running_hidden if (use_internal_hidden and hidden is None) else hidden
        encoded = self.encode(spatial, global_vec, hidden=h_in, early_exit_kl=early_exit_kl)
        if use_internal_hidden and encoded["hidden"] is not None:
            self._running_hidden = encoded["hidden"].detach()

        ctx = encoded["ctx"]
        raw_card_logits = encoded["card_logits"]
        assert ctx is not None and raw_card_logits is not None

        dummy_zone = raw_card_logits.new_zeros((1, NUM_ZONES))
        masked_card_logits, _ = apply_legal_masks(
            raw_card_logits,
            dummy_zone,
            legal_card_mask=card_mask,
        )
        card_probs = F.softmax(masked_card_logits, dim=-1).squeeze(0)  # [5]

        if deterministic:
            chosen_slot = int(torch.argmax(masked_card_logits, dim=-1).item())
        else:
            chosen_slot = int(torch.multinomial(card_probs, num_samples=1).item())

        hand_ids = [int(round(float(v))) for v in global_vec[0, 4:8].tolist()]
        slot_is_spell = [False] + [is_card_spell(cid) if cid >= 0 else False for cid in hand_ids]

        # Batch every legal hand slot (plus the chosen slot, defensively) into ONE decode call.
        legal_bits = card_mask[0].tolist()
        decode_slots = [s for s in range(1, NUM_CARD_CHOICES) if legal_bits[s]]
        if chosen_slot > 0 and chosen_slot not in decode_slots:
            decode_slots.append(chosen_slot)

        zone_probs_by_slot: dict[int, torch.Tensor] = {}
        top_candidates: list[tuple[float, str, int, int]] = []
        if decode_slots:
            k = len(decode_slots)
            spatial_map = encoded["spatial_map"]
            batched_encoded = {
                "ctx": ctx.expand(k, -1),
                "slot_embs": encoded["slot_embs"].expand(k, -1, -1),
                "card_logits": raw_card_logits.expand(k, -1),
                "spatial_map": spatial_map.expand(k, -1, -1, -1) if spatial_map is not None else None,
            }
            slot_tensor = torch.tensor(decode_slots, dtype=torch.long, device=device)
            z_raw = self.decode_zone_logits(batched_encoded, card_choice=slot_tensor)  # [k, 96]
            spell_tensor = torch.tensor([slot_is_spell[s] for s in decode_slots], dtype=torch.bool, device=device)
            _, z_masked = apply_legal_masks(
                masked_card_logits.expand(k, -1),
                z_raw,
                legal_tile_mask=tile_mask.expand(k, -1, -1),
                is_spell_mask=spell_tensor,
            )
            z_probs_all = F.softmax(z_masked, dim=-1)  # [k, 96]
            best_zones = torch.argmax(z_probs_all, dim=-1).tolist()
            for row, slot_i in enumerate(decode_slots):
                z_probs = z_probs_all[row]
                zone_probs_by_slot[slot_i] = z_probs
                cname = card_name_from_id(hand_ids[slot_i - 1])
                if cname is None or not legal_bits[slot_i]:
                    continue
                best_z = int(best_zones[row])
                joint_p = float(card_probs[slot_i].item() * z_probs[best_z].item())
                top_candidates.append((joint_p, cname, best_z // TACTICAL_COLS, best_z % TACTICAL_COLS))

        if chosen_slot > 0:
            chosen_z_probs = zone_probs_by_slot[chosen_slot]
            if deterministic:
                zone_idx = int(torch.argmax(chosen_z_probs).item())
            else:
                zone_idx = int(torch.multinomial(chosen_z_probs, num_samples=1).item())
            action_zone_xy = [zone_idx // TACTICAL_COLS, zone_idx % TACTICAL_COLS]
            heatmap_tensor = chosen_z_probs.reshape(TACTICAL_ROWS, TACTICAL_COLS)
        else:
            action_zone_xy = [0, 0]
            if zone_probs_by_slot:
                best_playable_slot = max(zone_probs_by_slot, key=lambda s: float(card_probs[s].item()))
                heatmap_tensor = zone_probs_by_slot[best_playable_slot].reshape(TACTICAL_ROWS, TACTICAL_COLS)
            else:
                heatmap_tensor = torch.zeros((TACTICAL_ROWS, TACTICAL_COLS), dtype=torch.float32, device=device)

        heatmap_clamped = heatmap_tensor.clamp(0.0, 1.0)
        top_candidates.sort(key=lambda item: item[0], reverse=True)
        top3_plays = [
            {"card": cname, "zone": [int(r), int(c)], "prob": float(min(1.0, max(0.0, prob)))}
            for prob, cname, r, c in top_candidates[:3]
        ]

        win_prob = float(torch.sigmoid(self.win_head(ctx)).item())
        est_enemy_elixir = float((10.0 * torch.sigmoid(self.enemy_elixir_head(ctx))).item())
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "action_card_slot": int(chosen_slot),
            "action_zone_xy": action_zone_xy,
            "heatmap_8x12": heatmap_clamped.cpu().tolist(),
            "top3_plays": top3_plays,
            "win_prob": min(1.0, max(0.0, win_prob)),
            "est_enemy_elixir": min(10.0, max(0.0, est_enemy_elixir)),
            "inference_ms": float(inference_ms),
        }


def build_model(variant: str = "final") -> nn.Module:
    """Build a blank-weight ClashRoyaleNet for the requested architecture variant."""
    return ClashRoyaleNet(variant=variant)


def select_action(
    model: ClashRoyaleNet,
    obs: Mapping[str, Any],
    deterministic: bool = False,
    hidden: torch.Tensor | None = None,
    early_exit_kl: float | None = None,
) -> dict[str, Any]:
    """Module-level wrapper calling model.select_action(obs, deterministic=...)."""
    return model.select_action(
        obs,
        deterministic=deterministic,
        hidden=hidden,
        early_exit_kl=early_exit_kl,
    )
