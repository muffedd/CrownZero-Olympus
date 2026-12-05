"""Re-extract real phone states from recorded match videos into states.npz files for ml/finetune_live.py.

    python scripts/videos_to_states.py --out data/live_capture/real_matches runs/demo_matches/*.mp4

Each video is decoded at --fps (default 2, the decision rate), every frame goes through vision.state_extractor.Extractor,
and in-match frames are written to <out>/<video stem>/states.npz with the same keys state_extractor.py writes
(spatial_grid, global_vector, legal_card_mask, legal_tile_mask, timestamps) plus episode_id = one per video.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
W, H = 720, 1600


def extract(args):
    video, out_root, fps, ep = args
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from vision.state_extractor import Extractor

    E = Extractor()
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps},scale={W}:{H}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    sp, g, cm, tm, ts = [], [], [], [], []
    n, i = W * H * 3, 0
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        im = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        s = E(im)
        i += 1
        if s is None:
            continue
        sp.append(s["spatial"].astype(np.float32)); g.append(s["glob"].astype(np.float32))
        cm.append(np.asarray(s["card_mask"], np.uint8)); tm.append(np.asarray(s["tile_mask"], np.uint8))
        ts.append(int(i * 1000 / fps))
    proc.wait()
    if not sp:
        return video.name, i, 0
    d = Path(out_root) / video.stem
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "states.npz", spatial_grid=np.stack(sp), global_vector=np.stack(g),
                        legal_card_mask=np.stack(cm), legal_tile_mask=np.stack(tm), timestamps=np.asarray(ts, np.int64),
                        episode_id=np.full(len(sp), ep, np.int64))
    return video.name, i, len(sp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("videos", nargs="+", type=Path)
    a = ap.parse_args()
    jobs = [(v, a.out, a.fps, k) for k, v in enumerate(sorted(a.videos)) if v.stat().st_size > 0]
    total = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for name, frames, kept in ex.map(extract, jobs):
            total += kept
            print(f"{name}: {kept}/{frames} in-match frames", flush=True)
    print(f"total in-match states: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
