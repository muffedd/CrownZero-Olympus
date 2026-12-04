"""SpatialPolicyNet: blank-weight CNN + GRU policy for the Clash Royale agent.

Pure function approximator: no gameplay rules live here. Legality masking is in
ml/masks.py and is applied outside the network.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor, nn

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "base.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed every RNG the model touches (python, torch CPU)."""
    random.seed(seed)
    torch.manual_seed(seed)


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GRU):
        for name, p in module.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.zeros_(p)


class SpatialPolicyNet(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        m = cfg["model"] if "model" in cfg else cfg
        if m.get("zone_head", "per_card") != "per_card":
            raise ValueError("only zone_head: per_card is implemented")

        self.spatial_channels: int = int(m["spatial_channels"])
        self.height: int = int(m["height"])
        self.width: int = int(m["width"])
        self.global_dim: int = int(m["global_dim"])
        self.num_cards: int = int(m["num_cards"])
        self.num_zones: int = int(m["num_zones"])
        self.hidden: int = int(m["hidden"])
        g_proj = int(m["global_proj"])

        layers = []
        in_ch = self.spatial_channels
        for out_ch in m["conv_channels"]:
            layers += [nn.Conv2d(in_ch, int(out_ch), 3, stride=1, padding=1), nn.ReLU()]
            in_ch = int(out_ch)
        layers += [
            nn.Flatten(),
            nn.Linear(in_ch * self.height * self.width, self.hidden),
            nn.ReLU(),
        ]
        self.trunk = nn.Sequential(*layers)
        self.global_proj = nn.Sequential(nn.Linear(self.global_dim, g_proj), nn.ReLU())
        self.gru = nn.GRU(self.hidden + g_proj, self.hidden, batch_first=True)

        self.card_head = nn.Linear(self.hidden, self.num_cards)
        self.zone_head = nn.Linear(self.hidden, self.num_cards * self.num_zones)
        self.win_head = nn.Linear(self.hidden, 1)
        self.elixir_head = nn.Linear(self.hidden, 1)

        self.apply(_init_weights)

    def features(
        self, spatial: Tensor, global_vec: Tensor, h: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Shared trunk + GRU (sequence of length 1). Returns (z [B,hidden], h_new [1,B,hidden]).

        Training code may put extra heads on z (e.g. a PPO value head); they are not exported.
        """
        b = spatial.shape[0]
        feat = torch.cat([self.trunk(spatial), self.global_proj(global_vec)], dim=1)
        if h is None:
            h = torch.zeros(1, b, self.hidden, dtype=feat.dtype, device=feat.device)
        out, h_new = self.gru(feat.unsqueeze(1), h)
        return out[:, 0], h_new

    def heads(self, z: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """z [B,hidden] -> (card_logits [B,5], zone_logits [B,5,96], win_logit [B,1], enemy_elixir [B,1])."""
        zone_logits = self.zone_head(z).view(z.shape[0], self.num_cards, self.num_zones)
        return self.card_head(z), zone_logits, self.win_head(z), self.elixir_head(z)

    def forward_core(
        self, spatial: Tensor, global_vec: Tensor, h: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """spatial [B,C,H,W], global_vec [B,G], h [1,B,hidden] or None (zeros).

        Treated as a sequence of length 1. Returns
        (card_logits [B,5], zone_logits [B,5,96], win_logit [B,1],
         enemy_elixir [B,1], h_new [1,B,hidden]).
        """
        z, h_new = self.features(spatial, global_vec, h)
        card_logits, zone_logits, win_logit, enemy_elixir = self.heads(z)
        return card_logits, zone_logits, win_logit, enemy_elixir, h_new

    def forward(self, spatial: Tensor, global_vec: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """PUBLIC CONTRACT: zero hidden state, returns
        (card_logits, zone_logits, win_logit, enemy_elixir)."""
        card, zone, win, elix, _ = self.forward_core(spatial, global_vec, None)
        return card, zone, win, elix


def build_model(cfg: Dict[str, Any], seed: Optional[int] = None) -> SpatialPolicyNet:
    if seed is None:
        seed = int(cfg.get("seeds", [0])[0])
    set_seed(seed)
    return SpatialPolicyNet(cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
