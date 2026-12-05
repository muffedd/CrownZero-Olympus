import torch

from ml.masks import MASK_VALUE, WAIT_INDEX, apply_masks, build_card_mask
from tests.conftest import make_inputs


def test_build_card_mask():
    hand = torch.tensor([[True, True, False, True]])
    costs = torch.tensor([[3.0, 5.0, 2.0, 4.0]])
    elixir = torch.tensor([[4.0]])
    mask = build_card_mask(hand, costs, elixir)
    assert mask[0, WAIT_INDEX]
    slots = [i for i in range(5) if i != WAIT_INDEX]
    assert mask[0, slots].tolist() == [True, False, False, True]


def test_mask_value_is_contract():
    card = torch.zeros(1, 5)
    zone = torch.zeros(1, 5, 96)
    cm = torch.zeros(1, 5, dtype=torch.bool)
    mc, mz = apply_masks(card, zone, cm, torch.zeros(1, 96, dtype=torch.bool))
    assert MASK_VALUE == -1e9
    assert mc[0, 1].item() == MASK_VALUE and mz.max().item() == MASK_VALUE


def test_masked_card_never_argmax(cfg, model):
    s, g = make_inputs(cfg, 8)
    with torch.no_grad():
        card, zone, _, _ = model(s, g)
    # make the illegal card the raw argmax, then mask it
    best = card.argmax(dim=1)
    card_mask = torch.ones_like(card, dtype=torch.bool)
    card_mask[torch.arange(8), best] = False
    zone_mask = torch.ones(8, 96, dtype=torch.bool)
    mc, _ = apply_masks(card, zone, card_mask, zone_mask)
    chosen = mc.argmax(dim=1)
    legal = card_mask.clone()
    legal[:, WAIT_INDEX] = True
    assert legal[torch.arange(8), chosen].all()
    assert (chosen[best != WAIT_INDEX] != best[best != WAIT_INDEX]).all()


def test_only_wait_legal_no_nan(cfg, model):
    s, g = make_inputs(cfg, 4)
    with torch.no_grad():
        card, zone, _, _ = model(s, g)
    card_mask = torch.zeros(4, 5, dtype=torch.bool)  # even wait "illegal": must be forced legal
    zone_mask = torch.zeros(4, 5, 96, dtype=torch.bool)  # no legal zones at all
    mc, mz = apply_masks(card, zone, card_mask, zone_mask)
    pc = torch.softmax(mc, dim=1)
    pz = torch.softmax(mz, dim=-1)
    assert torch.isfinite(pc).all() and torch.isfinite(pz).all()
    assert torch.allclose(pc[:, WAIT_INDEX], torch.ones(4))
    assert torch.isfinite(torch.log_softmax(mc, dim=1)).all()


def test_masked_zones_zero_prob(cfg, model):
    s, g = make_inputs(cfg, 8)
    with torch.no_grad():
        card, zone, _, _ = model(s, g)
    gen = torch.Generator().manual_seed(7)
    zone_mask = torch.rand(8, 5, 96, generator=gen) > 0.5
    zone_mask[..., 0] = True
    _, mz = apply_masks(card, zone, torch.ones(8, 5, dtype=torch.bool), zone_mask)
    p = torch.softmax(mz, dim=-1)
    assert torch.isfinite(p).all()
    assert (p[~zone_mask] < 1e-30).all()
    torch.testing.assert_close(p.sum(-1), torch.ones(8, 5))


def test_zone_mask_broadcast(cfg, model):
    s, g = make_inputs(cfg, 2)
    with torch.no_grad():
        card, zone, _, _ = model(s, g)
    zm = torch.zeros(2, 96, dtype=torch.bool)
    zm[:, 10:20] = True
    _, mz = apply_masks(card, zone, torch.ones(2, 5, dtype=torch.bool), zm)
    p = torch.softmax(mz, dim=-1)
    assert p[..., :10].max() < 1e-30 and p[..., 20:].max() < 1e-30
