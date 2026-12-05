"""The TorchScript files in checkpoints/ must stay loadable by the policy server and match their sidecars."""
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
SIDECARS = sorted((ROOT / "checkpoints").glob("*.json"))


@pytest.mark.parametrize("sidecar", SIDECARS, ids=[p.stem for p in SIDECARS])
def test_checkpoint_serves(sidecar):
    from contracts.validators import SCHEMA, mock_state_frame
    from serve.policy_server import Policy

    meta = json.loads(sidecar.read_text())
    pt = sidecar.with_name(meta["file"])
    assert pt.exists(), f"{sidecar.name} names a missing file {meta['file']}"
    policy = Policy(pt)
    assert sum(p.numel() for p in policy.model.parameters()) == meta["param_count"]
    assert meta["param_count"] < SCHEMA["model_constraints"]["max_parameters"]
    for i in range(3):
        msg = policy.act(mock_state_frame(i))
        assert 0 <= msg["action_card_slot"] <= 4 and 0.0 <= msg["est_enemy_elixir"] <= 10.0


TRAINED = [p for p in SIDECARS if json.loads(p.read_text()).get("training")]


@pytest.mark.parametrize("sidecar", TRAINED, ids=[p.stem for p in TRAINED])
def test_trained_checkpoint_matches_state_dict(sidecar, cfg):
    """The TorchScript file and the audit's state_dict hold the same weights, and the sidecar
    records an evaluation that beats the blank-weight baseline."""
    from ml.model import build_model

    meta = json.loads(sidecar.read_text())
    pt = sidecar.with_name(meta["file"])
    sd = pt.with_name(pt.stem + "_state_dict.pt")
    net = build_model(cfg, seed=0).eval()
    net.load_state_dict(torch.load(sd, map_location="cpu", weights_only=True), strict=True)
    ts = torch.jit.load(str(pt), map_location="cpu")
    m = cfg["model"]
    g = torch.Generator().manual_seed(0)
    s, v = torch.rand(4, m["spatial_channels"], m["height"], m["width"], generator=g), torch.rand(4, 20, generator=g)
    with torch.no_grad():
        out, ref = ts(s, v), net(s, v)
    torch.testing.assert_close(out["card_logits"], ref[0])
    torch.testing.assert_close(out["zone_logits"], ref[1])
    torch.testing.assert_close(out["enemy_elixir"], ref[3] * 10.0)

    ev = meta["evaluation"]
    trained = {r["opponent"]: r["win_rate"] for r in ev["trained"]}
    base = {r["opponent"]: r["win_rate"] for r in ev["blank_weight_baseline"]}
    assert trained["passive"] > base["passive"]
