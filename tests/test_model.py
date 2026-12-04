import math

import pytest
import torch

from ml.masks import WAIT_INDEX
from ml.model import build_model, count_params
from tests.conftest import make_inputs


@pytest.mark.parametrize("batch", [1, 8])
def test_shapes(cfg, model, batch):
    m = cfg["model"]
    with torch.no_grad():
        card, zone, win, elix = model(*make_inputs(cfg, batch))
    assert card.shape == (batch, m["num_cards"])
    assert zone.shape == (batch, m["num_cards"], m["num_zones"])
    assert win.shape == (batch, 1)
    assert elix.shape == (batch, 1)


def test_forward_core_hidden(cfg, model):
    s, g = make_inputs(cfg, 4)
    with torch.no_grad():
        *_, h1 = model.forward_core(s, g, None)
        assert h1.shape == (1, 4, cfg["model"]["hidden"])
        out2 = model.forward_core(s, g, h1)
        out0 = model.forward_core(s, g, None)
    assert not torch.allclose(out2[0], out0[0])  # hidden state is actually used


def test_contract_dtype(cfg, model):
    s, g = make_inputs(cfg, 8)
    assert s.dtype == g.dtype == torch.float32
    with torch.no_grad():
        outs = model(s, g)
    for o in outs:
        assert o.dtype == torch.float32
        assert torch.isfinite(o).all()


def test_param_budget(cfg, model):
    total = count_params(model)
    under_target = total < cfg["param_target_max"]
    print(f"\ntotal params={total:,} under_cap={total < cfg['param_cap']} under_4M={under_target}")
    assert total < cfg["param_cap"]
    assert total < 10_000_000


def test_determinism(cfg):
    s, g = make_inputs(cfg, 2)
    with torch.no_grad():
        a = build_model(cfg, seed=0).eval()(s, g)
        b = build_model(cfg, seed=0).eval()(s, g)
        c = build_model(cfg, seed=1).eval()(s, g)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    assert not torch.allclose(a[0], c[0])


def test_all_config_seeds_build(cfg):
    s, g = make_inputs(cfg, 1)
    outs = [build_model(cfg, seed=sd).eval()(s, g)[0] for sd in cfg["seeds"]]
    assert len(outs) == 3
    assert not torch.allclose(outs[0], outs[1]) and not torch.allclose(outs[1], outs[2])


def test_script(cfg, model):
    scripted = torch.jit.script(model)
    s, g = make_inputs(cfg, 8)
    with torch.no_grad():
        eager = model(s, g)
        script = scripted(s, g)
    for e, sc in zip(eager, script):
        torch.testing.assert_close(sc, e, atol=1e-5, rtol=0)


def test_backward(cfg):
    model = build_model(cfg, seed=0).train()
    s, g = make_inputs(cfg, 8)
    card, zone, win, elix = model(s, g)
    loss = (
        torch.nn.functional.cross_entropy(card, torch.full((8,), WAIT_INDEX, dtype=torch.long))
        + torch.nn.functional.cross_entropy(zone.flatten(0, 1), torch.zeros(8 * 5, dtype=torch.long))
        + torch.nn.functional.binary_cross_entropy_with_logits(win, torch.ones(8, 1))
        + torch.nn.functional.mse_loss(elix, torch.full((8, 1), 0.5))
    )
    assert math.isfinite(loss.item())
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"
