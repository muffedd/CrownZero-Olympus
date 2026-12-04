"""Export SpatialPolicyNet to a TorchScript .pt plus a JSON sidecar.

Usage:
  python export/export_ts.py --tag v0-dummy --seed 0
  python export/export_ts.py --config ml/configs/base.yaml --ckpt runs/x/best.pt --tag bc-x

Writes checkpoints/<tag>_<params>M.pt and checkpoints/<tag>_<params>M.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402

from ml.masks import MASK_VALUE, WAIT_INDEX  # noqa: E402
from ml.model import DEFAULT_CONFIG, SpatialPolicyNet, build_model, count_params, load_config  # noqa: E402

OUTPUT_NAMES = ["card_logits", "zone_logits", "win_logit", "enemy_elixir"]
# The net predicts enemy elixir / 10 (docs/DATA_FORMAT.md); serve/policy_server.py reads elixir units.
ELIXIR_SCALE = 10.0


class ServedPolicy(nn.Module):
    """The module that gets exported: what serve/policy_server.py loads.

    Returns a dict keyed by OUTPUT_NAMES, with enemy_elixir in elixir units (0..10).
    """

    def __init__(self, net: SpatialPolicyNet) -> None:
        super().__init__()
        self.net = net
        self.elixir_scale: float = ELIXIR_SCALE

    def forward(self, spatial: Tensor, global_vec: Tensor) -> Dict[str, Tensor]:
        card, zone, win, elix = self.net(spatial, global_vec)
        return {"card_logits": card, "zone_logits": zone, "win_logit": win, "enemy_elixir": elix * self.elixir_scale}


def _git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":!checkpoints"], cwd=ROOT, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _example_inputs(m: Dict[str, Any], batch: int = 1, seed: int = 1234):
    g = torch.Generator().manual_seed(seed)
    spatial = torch.rand(batch, m["spatial_channels"], m["height"], m["width"], generator=g)
    global_vec = torch.rand(batch, m["global_dim"], generator=g)
    return spatial, global_vec


def to_torchscript(model: nn.Module, example) -> tuple[torch.jit.ScriptModule, str]:
    try:
        return torch.jit.script(model), "script"
    except Exception as e:  # noqa: BLE001
        print(f"torch.jit.script failed ({type(e).__name__}: {e}); falling back to trace on forward")
        return torch.jit.trace(model, example, strict=False), "trace"


def time_forward(module, example, runs: int = 100, warmup: int = 20) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            module(*example)
        t0 = time.perf_counter()
        for _ in range(runs):
            module(*example)
    return (time.perf_counter() - t0) * 1000.0 / runs


def export(
    cfg: Dict[str, Any],
    tag: str,
    seed: int = 0,
    ckpt: Optional[str | Path] = None,
    out_dir: str | Path = ROOT / "checkpoints",
    model: Optional[SpatialPolicyNet] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    m = cfg["model"]
    if model is None:
        model = build_model(cfg, seed=seed)
        if ckpt is not None:
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
    model = model.eval()

    n_params = count_params(model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_{n_params / 1e6:.2f}M"
    pt_path, json_path = out_dir / f"{stem}.pt", out_dir / f"{stem}.json"

    served = ServedPolicy(model).eval()
    example = _example_inputs(m)
    ts, method = to_torchscript(served, example)
    print(f"export method: {method}")
    ts.save(str(pt_path))

    # Round trip on the saved file.
    loaded = torch.jit.load(str(pt_path), map_location="cpu")
    loaded.eval()
    with torch.no_grad():
        eager = served(*example)
        got = loaded(*example)
    expected_shapes = [
        (1, m["num_cards"]),
        (1, m["num_cards"], m["num_zones"]),
        (1, 1),
        (1, 1),
    ]
    assert isinstance(got, dict) and list(got) == OUTPUT_NAMES, f"outputs {type(got).__name__}, expected dict {OUTPUT_NAMES}"
    for name, shp in zip(OUTPUT_NAMES, expected_shapes):
        e, g = eager[name], got[name]
        assert tuple(g.shape) == shp, f"{name}: shape {tuple(g.shape)} != {shp}"
        assert g.dtype == torch.float32, f"{name}: dtype {g.dtype}"
        torch.testing.assert_close(g, e, atol=1e-5, rtol=0, msg=f"{name}: loaded != eager")
    ms = time_forward(loaded, example)
    print(f"round trip OK; loaded-model CPU forward (batch 1, avg of 100): {ms:.3f} ms")

    meta = {
        "file": pt_path.name,
        "tag": tag,
        "param_count": n_params,
        "torch_version": torch.__version__,
        "export_method": method,
        "weights": f"trained state_dict from {Path(ckpt).name}" if ckpt else "untrained random weights",
        "seed": seed,
        "git_commit": _git_commit(),
        "inputs": [
            {"name": "spatial", "shape": ["B", m["spatial_channels"], m["height"], m["width"]], "dtype": "float32",
             "note": "4 stacked frames x 14 channels, oldest frame first"},
            {"name": "global_vec", "shape": ["B", m["global_dim"]], "dtype": "float32"},
        ],
        "outputs": [
            {"name": n, "shape": ["B"] + list(s[1:])} for n, s in zip(OUTPUT_NAMES, expected_shapes)
        ],
        "output_type": "dict",
        "enemy_elixir_units": "elixir, 0..10 (net output x 10)",
        "card_index_convention": {str(WAIT_INDEX): "wait / no-op", "1..4": "hand slots 0..3"},
        "mask_value": MASK_VALUE,
        "masks_applied_in_model": False,
        "gru_state": "reset to zeros on every forward() call",
        "loaded_forward_ms_batch1": round(ms, 4),
        **(extra_meta or {}),
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    size_mb = pt_path.stat().st_size / 1e6
    print(f"saved {pt_path} ({size_mb:.2f} MB) and {json_path.name}")
    return {"pt": pt_path, "json": json_path, "method": method, "ms": ms, "size_mb": size_mb, "params": n_params}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--ckpt", default=None, help="optional state_dict path; omit for blank weights")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints"))
    args = ap.parse_args(argv)
    export(load_config(args.config), args.tag, args.seed, args.ckpt, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
