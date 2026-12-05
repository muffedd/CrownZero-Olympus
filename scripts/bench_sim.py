"""Measure simulator speed: environment steps per second for 1 and 64 environments.

    python scripts/bench_sim.py                         # 1 and 64 envs, 5 s each
    python scripts/bench_sim.py --envs 1 16 64 --seconds 10

The policy is random over legal cards (no model), so this times the simulator and the batching
code only, not a network. Numbers depend on the CPU: run it on the machine you quote them from.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.league_env import VectorizedClashEnv  # noqa: E402
from sim.league_opponents import RandomBot  # noqa: E402


def bench(num_envs: int, seconds: float, seed: int = 0) -> float:
    """Return environment steps per second (steps summed over all envs)."""
    rng = np.random.default_rng(seed)
    vec = VectorizedClashEnv(num_envs=num_envs, opponent_factory=lambda i: RandomBot(seed=seed + i), seed=seed)
    obs, _ = vec.reset(seed=seed)
    steps = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        card_mask = obs["legal_card_mask"].astype(bool)
        card_mask[:, 0] = True
        slots = np.array([rng.choice(np.flatnonzero(m)) for m in card_mask], dtype=np.int64)
        zones = np.stack([rng.integers(4, 8, size=num_envs), rng.integers(0, 12, size=num_envs)], axis=1)
        obs, *_ = vec.step({"action_card_slot": slots, "action_zone_xy": zones.astype(np.int64)})
        steps += num_envs
    elapsed = time.perf_counter() - start
    vec.close()
    return steps / elapsed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", type=int, nargs="+", default=[1, 64], help="env counts to time (default: 1 64)")
    ap.add_argument("--seconds", type=float, default=5.0, help="seconds per setting (default: 5)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    print(f"python {platform.python_version()} on {platform.platform()}, {platform.processor() or 'unknown cpu'}")
    for n in args.envs:
        print(f"{n:>3} envs: {bench(n, args.seconds, args.seed):>10,.0f} steps/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
