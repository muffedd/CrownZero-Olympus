"""Compare a calibrated checkpoint against the frozen one on recorded live phone states.

    python scripts/calibration_drift.py <frozen.pt> <calibrated.pt> <states.npz|dir> [--out report.json]

Reports top-1 card / zone agreement, mean KL(frozen || calibrated) on both heads, and win-prob
shift. A calibrated model should agree on almost every decision (it is a small residual nudge).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from ml.finetune_live import load_live_states, load_state_dict_file  # noqa: E402
from ml.league_model import apply_legal_masks, build_model  # noqa: E402
from ml.train_ppo_league import kl_from_logits  # noqa: E402


def _load(path: str, variant: str) -> torch.nn.Module:
    m = build_model(variant=variant)
    m.load_state_dict(load_state_dict_file(path), strict=True)
    return m.eval()


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frozen"); ap.add_argument("calibrated"); ap.add_argument("data")
    ap.add_argument("--variant", default="final"); ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = load_live_states(a.data)
    sp, gv = torch.from_numpy(d["spatial"]), torch.from_numpy(d["global_vec"])
    cm = torch.from_numpy(d["legal_card_mask"].astype(bool)); tm = torch.from_numpy(d["legal_tile_mask"].astype(bool))
    f, c = _load(a.frozen, a.variant), _load(a.calibrated, a.variant)

    fo, co = f(sp, gv), c(sp, gv)
    fc, fz = apply_legal_masks(fo["card_logits"], fo["zone_logits"], legal_card_mask=cm, legal_tile_mask=tm)
    cc, cz = apply_legal_masks(co["card_logits"], co["zone_logits"], legal_card_mask=cm, legal_tile_mask=tm)
    report = {
        "samples": int(sp.shape[0]),
        "episodes": int(len(set(d["episode_id"].tolist()))),
        "card_top1_agreement": float((fc.argmax(-1) == cc.argmax(-1)).float().mean()),
        "zone_top1_agreement": float((fz.argmax(-1) == cz.argmax(-1)).float().mean()),
        "kl_card": float(kl_from_logits(fc, cc).mean()),
        "kl_zone": float(kl_from_logits(fz, cz).mean()),
        "mean_abs_win_prob_shift": float((torch.sigmoid(fo["win_logit"]) - torch.sigmoid(co["win_logit"])).abs().mean()),
        "calibrated_sha256": hashlib.sha256(Path(a.calibrated).read_bytes()).hexdigest(),
    }
    print(json.dumps(report, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
