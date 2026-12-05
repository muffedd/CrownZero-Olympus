import json

import torch

from export.export_ts import export


def test_export_round_trip(cfg, tmp_path):
    res = export(cfg, tag="test", seed=0, out_dir=tmp_path)
    assert res["pt"].exists() and res["json"].exists()
    assert res["pt"].name.startswith("test_") and res["pt"].name.endswith("M.pt")
    meta = json.loads(res["json"].read_text())
    assert meta["weights"] == "untrained random weights"
    assert meta["export_method"] == "script"
    assert meta["param_count"] < cfg["param_cap"]
    loaded = torch.jit.load(str(res["pt"]), map_location="cpu")
    m = cfg["model"]
    out = loaded(torch.rand(1, m["spatial_channels"], m["height"], m["width"]), torch.rand(1, m["global_dim"]))
    assert isinstance(out, dict)
    assert {k: tuple(v.shape) for k, v in out.items()} == {
        "card_logits": (1, 5), "zone_logits": (1, 5, 96), "win_logit": (1, 1), "enemy_elixir": (1, 1)}


def test_export_elixir_in_elixir_units(cfg, tmp_path):
    from ml.model import build_model

    net = build_model(cfg, seed=0).eval()
    res = export(cfg, tag="elix", seed=0, out_dir=tmp_path, model=net)
    loaded = torch.jit.load(str(res["pt"]), map_location="cpu")
    m = cfg["model"]
    s, g = torch.rand(2, m["spatial_channels"], m["height"], m["width"]), torch.rand(2, m["global_dim"])
    with torch.no_grad():
        torch.testing.assert_close(loaded(s, g)["enemy_elixir"], net(s, g)[3] * 10.0)


def test_policy_server_loads_export(cfg, tmp_path):
    from contracts.validators import mock_state_frame
    from serve.policy_server import Policy

    res = export(cfg, tag="serve", seed=0, out_dir=tmp_path)
    msg = Policy(res["pt"]).act(mock_state_frame(0))
    assert 0 <= msg["action_card_slot"] <= 4


def test_export_from_state_dict(cfg, tmp_path):
    from ml.model import build_model

    sd_path = tmp_path / "sd.pt"
    torch.save(build_model(cfg, seed=2).state_dict(), sd_path)
    res = export(cfg, tag="fromckpt", seed=0, ckpt=sd_path, out_dir=tmp_path)
    meta = json.loads(res["json"].read_text())
    assert "sd.pt" in meta["weights"]
