"""Reproduce the Stage 2 evaluation benchmark on a frozen ClashRoyaleNet checkpoint.

Usage:
    python scripts/eval_release.py
    python scripts/eval_release.py --checkpoint stable_release/v4-frozen/model.pt --episodes 24 --seed 2026
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.league_model import build_model  # noqa: E402
from ml.train_ppo_league import evaluate_policy  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "stable_release" / "v4-frozen" / "model.pt")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--domain-rand", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = ap.parse_args(argv)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    model = build_model(variant="final").to(device)
    blob = torch.load(args.checkpoint, map_location=device, weights_only=True)
    sd = blob.get("model_state_dict", blob.get("state_dict", blob)) if isinstance(blob, dict) else blob
    model.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)
    model.eval()

    result = evaluate_policy(
        model,
        eval_episodes=args.episodes,
        frame_stack=4,
        reward_config=None,
        use_domain_rand=bool(args.domain_rand),
        seed=args.seed,
        device=device,
        opponents=("random", "aggro", "heavy"),
    )
    print(json.dumps({"checkpoint": str(args.checkpoint), "seed": args.seed, "domain_rand": args.domain_rand, **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
