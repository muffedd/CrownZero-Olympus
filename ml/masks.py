"""Legal-action masking. This is the ONLY hardcoded game logic allowed.

Card index convention (contracts/state_schema.json action_spec):
    WAIT_INDEX (0) = wait / no-op (always legal), 1..4 = hand slots 0..3.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

WAIT_INDEX: int = 0
NUM_HAND_SLOTS: int = 4
NUM_CARD_CHOICES: int = NUM_HAND_SLOTS + 1
# Contract value (state_schema.json). Finite, so softmax over a fully masked row
# is uniform rather than NaN.
MASK_VALUE: float = -1e9


def _mask_fill(dtype: torch.dtype) -> float:
    # -1e9 is representable in float32/float64/bfloat16; clamp for float16.
    return max(MASK_VALUE, torch.finfo(dtype).min)


def build_card_mask(hand_present: Tensor, card_costs: Tensor, elixir: Tensor) -> Tensor:
    """hand_present [B,4] bool, card_costs [B,4], elixir [B,1] (same units as costs).

    Returns card_mask [B,5] bool in card-index order; True = legal.
    """
    affordable = card_costs.to(elixir.dtype) <= elixir
    slots = hand_present.bool() & affordable
    mask = torch.zeros(slots.shape[0], NUM_CARD_CHOICES, dtype=torch.bool, device=slots.device)
    slot_idx = [i for i in range(NUM_CARD_CHOICES) if i != WAIT_INDEX]
    mask[:, slot_idx] = slots
    mask[:, WAIT_INDEX] = True
    return mask


def apply_masks(
    card_logits: Tensor, zone_logits: Tensor, card_mask: Tensor, zone_mask: Tensor
) -> Tuple[Tensor, Tensor]:
    """Set illegal logits to MASK_VALUE (-1e9).

    card_logits [B,5], zone_logits [B,5,96], card_mask [B,5] bool,
    zone_mask [B,5,96] or [B,96] bool (the latter broadcast to every card).
    Wait is forced legal regardless of card_mask. If a card row has no legal
    zone, all its zones become equal (uniform), still NaN-free.
    """
    card_mask = card_mask.bool().clone()
    card_mask[:, WAIT_INDEX] = True
    if zone_mask.dim() == 2:
        zone_mask = zone_mask.unsqueeze(1).expand_as(zone_logits)
    masked_cards = card_logits.masked_fill(~card_mask, _mask_fill(card_logits.dtype))
    masked_zones = zone_logits.masked_fill(~zone_mask.bool(), _mask_fill(zone_logits.dtype))
    return masked_cards, masked_zones
