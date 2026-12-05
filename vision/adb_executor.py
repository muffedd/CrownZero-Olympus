"""Policy action -> screen taps. action_card_slot 0 = wait, 1-4 = hand slot 0-3; action_zone_xy = [row 0-7, col 0-11].
The 8 tactical rows span the whole arena, 2 spatial rows each.
  python vision/adb_executor.py --dry-run SLOT ROW COL
  python vision/adb_executor.py --dry-run --message FILE     policy_to_executor_and_ui JSON, '-' = stdin
--live really taps, and only after a fresh screenshot shows that the action is legal."""
import argparse, json, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from contracts.validators import SCHEMA, validate_action_message

CAL = json.loads((Path(__file__).parent / "calibration.json").read_text(encoding="utf-8"))
SPELLS = {c["name"] for c in SCHEMA["deck_config"]["cards"] if c["is_spell"]}
_SERIAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")


def validate_serial(serial):
    """Validate an ADB device serial or return None when unset."""
    if serial is None:
        return None
    if not isinstance(serial, str) or not _SERIAL_RE.match(serial):
        raise ValueError(f"invalid ADB device serial: {serial!r}")
    return serial


def from_message(msg):
    """Contract action message (dict or JSON text) -> (slot, row, col); raises ContractError if malformed."""
    m = validate_action_message(msg)
    return (m["action_card_slot"], *map(int, m["action_zone_xy"]))


def taps(slot, row, col, W, H):
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (slot, row, col, W, H)):
        raise ValueError(f"action and screen size must be integers: slot={slot!r} zone=[{row!r}, {col!r}] size={W!r}x{H!r}")
    if W <= 0 or H <= 0:
        raise ValueError(f"screen size must be positive: {W}x{H}")
    if not (0 <= slot <= 4 and 0 <= row < 8 and 0 <= col < 12):
        raise ValueError(f"action out of range: slot {slot} zone [{row}, {col}]")
    if slot == 0:
        return []
    a, b = CAL["hand_slots"][slot - 1], CAL["arena"]
    card = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    tile = (b[0] + (b[2] - b[0]) * (col + .5) / 12, b[1] + (b[3] - b[1]) * (row + .5) / 8)
    return [(round(x * W), round(y * H)) for x, y in (card, tile)]


def refusal(s, slot, row, col):
    """Why this action must not be tapped in extracted state s, or None if it is legal."""
    if s is None:
        return "no match on screen (timer unreadable)"
    if slot == 0:
        return None
    name = s["cards"][slot - 1]
    if name == "empty":
        return "hand slot is empty"
    if name is None or f"global_{3 + slot}" in s["uncertain"]:
        return f"hand slot is unreadable or not a locked-deck card ({name})"
    if not s["card_mask"][slot]:
        return f"{name} is not affordable at {round(s['glob'][0] * 10)} elixir"
    if name not in SPELLS and not s["tile_mask"][row, col]:
        return f"zone [{row}, {col}] is not legal for a troop"
    return None


def screen_size():
    """(W, H) of the phone; RuntimeError if there is no usable phone or its shape does not fit calibration.json."""
    try:
        r = subprocess.run(["adb", "shell", "wm", "size"], capture_output=True, text=True, timeout=10)
    except FileNotFoundError:
        raise RuntimeError("adb is not installed or not on PATH") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("adb did not answer within 10 s") from None
    sizes = re.findall(r"(\d+)x(\d+)", r.stdout)
    if r.returncode or not sizes:
        raise RuntimeError(f"no usable phone: {(r.stderr or r.stdout).strip() or 'adb gave no screen size'}")
    W, H = map(int, sizes[-1])  # last line = override size if one is set
    if abs(W / H / (1080 / 2408) - 1) > .02:  # boxes are screen fractions, so only the shape matters; also catches landscape
        raise RuntimeError(f"screen is {W}x{H}, but calibration.json was made on 1080x2408 portrait: recalibrate first")
    return W, H


def fresh_state():
    """Extract from a new screenshot, so this works while state_extractor.py is recording."""
    import cv2, numpy as np
    from vision.state_extractor import Extractor
    png = subprocess.run(["adb", "exec-out", "screencap", "-p"], capture_output=True, check=True, timeout=10).stdout
    im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    return Extractor()(cv2.cvtColor(cv2.resize(im, (720, 1600), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print the taps only")
    mode.add_argument("--live", action="store_true", help="tap the phone, if the action is legal right now")
    p.add_argument("--message", help="action message JSON file, '-' = stdin")
    p.add_argument("action", type=int, nargs="*", metavar="SLOT ROW COL")
    a = p.parse_args()
    if bool(a.message) == bool(a.action) or len(a.action) not in (0, 3):
        p.error("give either SLOT ROW COL or --message")
    act = from_message(sys.stdin.read() if a.message == "-" else Path(a.message).read_text(encoding="utf-8")) if a.message else a.action
    try:
        w, h = screen_size()
        pts = taps(*act, w, h)
    except (RuntimeError, ValueError) as e:
        sys.exit(f"ERROR {e}")
    if not pts:
        print("wait: no tap")
        return
    if a.dry_run:
        for x, y in pts:
            print(f"DRY-RUN adb shell input tap {x} {y}")
        return
    s = fresh_state()
    why = refusal(s, *act)
    if why:
        sys.exit(f"REFUSED {why}")
    t = int(time.time() * 1000)
    for x, y in pts:
        ix, iy = int(x), int(y)
        if not (0 <= ix <= w and 0 <= iy <= h):
            sys.exit(f"ERROR tap coordinates out of bounds ({w}x{h}): ({ix}, {iy})")
        subprocess.run(["adb", "shell", "input", "tap", str(ix), str(iy)], check=True, timeout=5)
        time.sleep(.15)  # let the card selection register before the tile tap
    print(json.dumps({"tapped_ms": t, "done_ms": int(time.time() * 1000), "card": s["cards"][act[0] - 1], "slot": act[0],
                      "zone": list(act[1:]), "pixels": pts, "elixir_before": round(float(s["glob"][0]) * 10),
                      "time_left_s": s["time_left"]}))


if __name__ == "__main__":
    main()
