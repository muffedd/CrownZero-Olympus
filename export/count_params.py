"""Print SpatialPolicyNet param count and per-module breakdown.

Exit 1 if total >= param_cap; warn if total > param_target_max.
Usage: python export/count_params.py [--config ml/configs/base.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.model import DEFAULT_CONFIG, build_model, count_params, load_config  # noqa: E402


def breakdown(model) -> dict:
    return {name: count_params(child) for name, child in model.named_children()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    model = build_model(cfg)
    total = count_params(model)
    cap, target = int(cfg["param_cap"]), int(cfg["param_target_max"])

    for name, n in breakdown(model).items():
        print(f"  {name:<12} {n:>12,}")
    print(f"  {'TOTAL':<12} {total:>12,}")

    if total >= cap:
        print(f"FAIL: total {total:,} >= param_cap {cap:,}", file=sys.stderr)
        return 1
    if total > target:
        print(f"WARN: total {total:,} > param_target_max {target:,}", file=sys.stderr)
    else:
        print(f"OK: under param_cap {cap:,} and param_target_max {target:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
