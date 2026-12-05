"""Unattended demo loop: keep the phone in matches while the live orchestrator plays, and cut one clip per match.

    python scripts/auto_match_loop.py --serial SERIAL --mode ladder      # home "Battle" button (normal match)
    python scripts/auto_match_loop.py --serial SERIAL --mode training    # menu -> Training Camp -> OK (vs AI)

The orchestrator does the playing; this script only navigates menus between matches (home -> match, end screen -> OK),
reads the result from the end screen ("Winner!" banner above = opponent, below = us), and cuts each match out of the
continuous proof recording into runs/demo_matches/matchNN_<result>.mp4. The first win is copied to runs/demo_win.mp4.
Screens are recognised by template matching against vision/templates/*.png (captured on a 1080x2408 phone).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TPL = {p.stem: cv2.imread(str(p)) for p in (ROOT / "vision" / "templates").glob("*.png")}
REC = ROOT / "runs" / "live_phone_proof.mp4"
OUT = ROOT / "runs" / "demo_matches"
LOG = OUT / "matches.jsonl"
DECISIONS = ROOT / "runs" / "live_decisions.jsonl"

# tap points on a 1080x2408 screen
HOME_BATTLE = (540, 1950)
MENU = (981, 300)
MENU_TRAINING = (645, 722)
DIALOG_OK = (735, 1398)
END_OK = (540, 2031)


class Phone:
    def __init__(self, serial: str) -> None:
        self.adb = ["adb", "-s", serial]

    def shot(self):
        png = subprocess.run(self.adb + ["exec-out", "screencap", "-p"], capture_output=True, timeout=15).stdout
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

    def tap(self, xy) -> None:
        subprocess.run(self.adb + ["shell", "input", "tap", str(xy[0]), str(xy[1])], capture_output=True, timeout=10)


def find(im, name: str, thr: float = 0.8):
    """-> (score, (x, y) centre) of the best match of template `name`, or None below thr."""
    t = TPL[name]
    if im is None or im.shape[0] < t.shape[0] or im.shape[1] < t.shape[1]:
        return None
    r = cv2.matchTemplate(im, t, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(r)
    if score < thr:
        return None
    return score, (loc[0] + t.shape[1] // 2, loc[1] + t.shape[0] // 2)


def classify(im) -> tuple[str, dict]:
    if im is None:
        return "unknown", {}
    ok = find(im, "end_ok", 0.75)
    if ok:
        w = find(im, "winner_text", 0.6)
        result = "unknown"
        if w:
            result = "loss" if w[1][1] < im.shape[0] * 0.45 else "win"
        return "end", {"result": result, "ok": ok[1]}
    qm = find(im, "quick_match", 0.8)
    if qm:
        return "quick_match", {"xy": qm[1]}
    if find(im, "dialog_ok", 0.8):
        return "dialog", {}
    if find(im, "menu_training", 0.8):
        return "menu", {}
    if find(im, "home_battle", 0.75):
        return "home", {}
    return "unknown", {}


def in_match_recently(max_age_s: float = 4.0) -> bool:
    """True while the orchestrator is producing fresh in-match decisions (its JSONL log is being appended)."""
    try:
        with open(DECISIONS, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - 4000))
            last = f.read().splitlines()[-1]
        d = json.loads(last)
        return time.time() - d["t"] < max_age_s and not d["meta"]["stale"]
    except Exception:
        return False


def cut_clip(t0: float, t1: float, name: str) -> Path | None:
    try:
        start = json.loads(REC.with_suffix(".start.json").read_text(encoding="utf-8"))["start_unix"]
    except Exception:
        return None
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / name
    ss, dur = max(0.0, t0 - start - 3), (t1 - t0) + 8
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ss:.2f}", "-i", str(REC), "-t", f"{dur:.2f}",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out)], capture_output=True, text=True)
    return out if r.returncode == 0 and out.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", required=True)
    ap.add_argument("--mode", choices=("ladder", "2v2", "1v1", "training"), default="ladder")
    ap.add_argument("--max-matches", type=int, default=50)
    ap.add_argument("--stop-after-win", action="store_true")
    a = ap.parse_args()
    phone = Phone(a.serial)
    OUT.mkdir(parents=True, exist_ok=True)
    n = len(list(OUT.glob("match*.mp4")))
    match_start = None
    last_action = 0.0
    last_end = 0.0
    wins = 0
    print(f"[loop] mode={a.mode} serial={a.serial}", flush=True)
    while n < a.max_matches:
        if in_match_recently():
            if match_start is None:
                match_start = time.time()
                print(f"[loop] match started {time.strftime('%H:%M:%S')}", flush=True)
            time.sleep(2)
            continue
        im = phone.shot()
        screen, info = classify(im)
        now = time.time()
        if screen == "end" and now - last_end < 25:
            phone.tap(info["ok"])  # same end screen still up: just dismiss it again, do not count it twice
            time.sleep(3)
        elif screen == "end":
            last_end = now
            n += 1
            res = info["result"]
            t0 = match_start or now - 190
            cv2.imwrite(str(OUT / f"match{n:02d}_{res}_end.png"), im)
            time.sleep(1.0)
            clip = cut_clip(t0, now, f"match{n:02d}_{a.mode}_{res}.mp4")
            rec = {"match": n, "mode": a.mode, "result": res, "start": t0, "end": now, "clip": str(clip) if clip else None}
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[loop] match {n} {res} clip={clip}", flush=True)
            if res == "win":
                wins += 1
                if clip and not (ROOT / "runs" / "demo_win.mp4").exists():
                    shutil.copy(clip, ROOT / "runs" / "demo_win.mp4")
            match_start = None
            phone.tap(info["ok"])
            time.sleep(4)
            if res == "win" and a.stop_after_win:
                break
        elif screen == "home" and now - last_action > 6:
            last_action = now
            if a.mode != "training":  # ladder / 2v2 / 1v1: the home Battle button plays the mode selected in-game
                phone.tap(HOME_BATTLE)
            else:
                phone.tap(MENU); time.sleep(1.5); phone.tap(MENU_TRAINING); time.sleep(2); phone.tap(DIALOG_OK)
            print(f"[loop] queued {a.mode} match {time.strftime('%H:%M:%S')}", flush=True)
            time.sleep(5)
        elif screen == "quick_match":  # 2v2: pair with a random teammate
            phone.tap(info["xy"]); time.sleep(5)
        elif screen == "dialog":
            phone.tap(DIALOG_OK); time.sleep(3)
        elif screen == "menu":
            phone.tap(MENU_TRAINING); time.sleep(2)
        else:
            time.sleep(2)  # loading / matchmaking / chest animations: wait
    print(f"[loop] done: {n} matches, {wins} wins", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
