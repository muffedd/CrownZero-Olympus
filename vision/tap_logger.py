"""Log where a person's finger leaves the phone screen, for data/state_action_inferrer.py --taps.

One JSON object per line: timestamp_ms (host clock, when the event arrived) and x, y as screen fractions.
A card is placed where the finger is lifted, whether it was tapped or dragged there.
Taps sent with `adb shell input tap` do not show up here. state_extractor.py live starts this by itself.
"""
import json, re, subprocess, sys, threading, time


def touch_device(listing):
    """(device path, x min, x max, y min, y max) from `getevent -lp`."""
    for block in listing.split("add device")[1:]:
        ax = [re.search(rf"ABS_MT_POSITION_{a}\s.*?min (-?\d+), max (\d+)", block) for a in "XY"]
        dev = re.search(r"/dev/input/\w+", block)
        if dev and all(ax) and "INPUT_PROP_DIRECT" in block:
            return (dev[0], *(int(v) for m in ax for v in m.groups()))
    raise RuntimeError("no touch screen in `adb shell getevent -lp`")


def lifts(lines, x0, x1, y0, y1):
    """Yield (x, y) screen fractions each time a finger is lifted. Fingers are kept apart by their slot."""
    slot, at = 0, {}
    for line in lines:
        p = line.split()
        if len(p) < 3 or p[-3] != "EV_ABS":
            continue
        name, v = p[-2], int(p[-1], 16)
        if name == "ABS_MT_SLOT":
            slot = v
        elif name in ("ABS_MT_POSITION_X", "ABS_MT_POSITION_Y"):
            at.setdefault(slot, {})[name[-1]] = v
        elif name == "ABS_MT_TRACKING_ID" and v == 0xffffffff and len(at.get(slot, ())) == 2:
            # the position stays: the phone only reports an axis that changed since the last touch
            yield (at[slot]["X"] - x0) / (x1 - x0 + 1), (at[slot]["Y"] - y0) / (y1 - y0 + 1)


class TapLogger:
    def __init__(self, path):
        r = subprocess.run(["adb", "shell", "getevent", "-lp"], capture_output=True, text=True, timeout=10)
        dev, *axes = touch_device(r.stdout)
        # -tt: without a terminal getevent holds its output back in a buffer
        self.proc = subprocess.Popen(["adb", "shell", "-tt", "getevent", "-l", dev], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.count = 0
        self.thread = threading.Thread(target=self._run, args=(path, axes), daemon=True)
        self.thread.start()

    def _run(self, path, axes):
        try:
            f = open(path, "w", encoding="utf-8")
        except OSError as e:  # a daemon thread would otherwise die without a word
            print(f"[tap_logger] cannot write {path}, taps are not logged: {e}", file=sys.stderr, flush=True)
            return
        with f:
            for x, y in lifts(self.proc.stdout, *axes):
                f.write(json.dumps({"timestamp_ms": int(time.time() * 1000), "x": round(x, 4), "y": round(y, 4)}) + "\n")
                f.flush()
                self.count += 1

    def close(self):
        self.proc.kill()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self.thread.join(2)
