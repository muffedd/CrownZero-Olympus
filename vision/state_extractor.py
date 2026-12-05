"""Phone frame -> canonical state (contracts/state_schema.json): spatial [14,16,12], global [20].

  python vision/state_extractor.py live OUT_DIR [max_seconds]   record a running match at 2 Hz (default 330 s, counted from the first match frame)
  python vision/state_extractor.py live --batch OUT_ROOT [max_seconds]   record match after match into OUT_ROOT/match_0001, match_0002, ...
  python vision/state_extractor.py replay DIR                   re-extract a recording offline
  python vision/state_extractor.py overlay IMAGE OUT_PNG        draw calibration boxes
Unreadable values are listed in `uncertain`, never silently trusted.
"""
import base64, json, shutil, subprocess, sys, time, warnings
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contracts.validators import SCHEMA, ContractError, validate_state_message
from vision.unit_types import channel, read_units

CAL = json.loads((HERE / "calibration.json").read_text())
LOCKED = {c["name"]: c["id"] for c in SCHEMA["deck_config"]["cards"]}
COST = {c["name"]: c["cost"] for c in SCHEMA["deck_config"]["cards"]}
TOWERS = ["ally_left", "ally_right", "ally_king", "enemy_left", "enemy_right", "enemy_king"]  # global_vector 13..18
MATCH_S, PLAY_NORM_S = 180.0, 10.0  # seconds; the normalisations in state_schema.json (global_vector 1 and 19)
TROOP_FIELDS = [f"spatial_{i}" for i in range(12)]


def crop(im, b):
    H, W = im.shape[:2]
    return im[int(b[1] * H):max(int(b[3] * H), int(b[1] * H) + 1), int(b[0] * W):int(b[2] * W)]


def card_key(art):
    """Card art, locally contrast-normalised so the grey-out and the light recharge wipe mostly cancel."""
    h, w = art.shape[:2]
    g = cv2.cvtColor(art[int(.16 * h):int(.72 * h), int(.14 * w):int(.86 * w)], cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = g - cv2.GaussianBlur(g, (0, 0), 4)
    d = np.clip(d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 5)) + 3), -2.5, 2.5)
    return cv2.GaussianBlur(d, (0, 0), 1).ravel() / (np.linalg.norm(cv2.GaussianBlur(d, (0, 0), 1)) + 1e-6)


def glyphs(im):
    """Timer glyph bitmaps, left to right (colon dropped by height)."""
    c = crop(im, CAL["timer_digits"])
    c = cv2.resize(c, (300, 124), interpolation=cv2.INTER_CUBIC)
    m = (c.min(2) > 170).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    bs = sorted((s for s in st[1:] if 50 < s[3] < 110 and s[2] > 12), key=lambda s: s[0])
    return [cv2.resize(m[y:y + h, x:x + w] * 255, (20, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            for x, y, w, h, _ in bs]


def gold(im, box):
    c = crop(im, box).astype(int)
    return ((c[..., 0] > 205) & (c[..., 1] > 170) & (c[..., 2] < 100)).mean() > 0.25  # tower rubble is duller


def bar_fill(im, box, ally):
    """Filled fraction of an HP bar (white = hit flash). A real fill is one unbroken run, so colour or white after a
    gap is a spell flash over the empty track -> None (unreadable). White touching the end of the fill is kept: it
    looks the same as a real hit flash on part of the fill (cards recording, frame 82)."""
    c = crop(im, box).astype(int).mean(0)
    r, g, b = c.T
    col = (b > r + 60) & (b > 170) if ally else (r > g + 90) & (r > 170)
    on = col | (c.min(1) > 215)
    if on.any():
        i = np.flatnonzero(on)
        if np.diff(i).max(initial=1) > 2:
            return None
        return (i[-1] + 1) / len(on)
    empty = np.abs(c - (65, 80, 113)).max(1) < 30  # bare ally track; enemy/king tracks fall through to None
    return 0.01 if empty.mean() > 0.8 else None    # alive, but the sliver is under one pixel


EMPTY, CARD_MIN = -1, 0.5


class Extractor:
    def __init__(self, detect_units: bool = True):
        self.detect_units = detect_units  # False: troop channels 0-11 stay empty (and flagged uncertain)
        with np.load(HERE / "templates.npz") as z:
            self.digits, self.digit_labels = z["digits"], z["digit_labels"]
            self.cards, self.names = z["cards"], [str(n) for n in z["card_names"]]
        self.hp = dict.fromkeys(TOWERS, 1.0)
        self.gone = dict.fromkeys(TOWERS, 0)
        self.slots, self.last_play, self.ref = [None] * 4, 0, None  # last_play in seconds since the match began
        self.left, self.overtime = None, None  # last timer reading; timer value overtime started from

    def timer(self, im):
        gs = glyphs(im)
        if len(gs) != 3:
            return None
        out = []
        for g in gs:
            d = np.abs(self.digits - g).mean((1, 2))
            if d.min() > 0.2:
                return None
            out.append(int(self.digit_labels[d.argmin()]))
        return out[0] * 60 + out[1] * 10 + out[2] if out[1] < 6 and out[0] <= 3 else None

    def card(self, im, box, hand=True):
        """-> template index, EMPTY, or None if unreadable. Selected cards sit ~1.5% higher."""
        best, k = 0, None
        for dy in (0, -.0075, -.0150) if hand else (0,):
            sc = self.cards @ card_key(crop(im, [box[0], box[1] + dy, box[2], box[3] + dy]))
            if sc.max() > best:
                best, k = sc.max(), int(sc.argmax())
        if best > CARD_MIN:
            return k
        c = crop(im, box).astype(int)
        blue = (c[..., 2] > c[..., 0] + 50) & (c[..., 0] < 60)
        return EMPTY if hand and blue.mean() > .9 else None

    def shake(self, im):
        """Camera-shake offset (screen fractions) from static scenery, relative to the first match frame."""
        H, W = im.shape[:2]
        x0, y0, x1, y1 = CAL["shake_patch"]
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        x0, y0, x1, y1, p = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H), 10
        if self.ref is None:
            self.ref = g[y0:y1, x0:x1].copy()
        m = cv2.matchTemplate(g[y0 - p:y1 + p, x0 - p:x1 + p], self.ref, cv2.TM_CCOEFF_NORMED)
        _, v, _, (x, y) = cv2.minMaxLoc(m)
        return ((x - p) / W, (y - p) / H) if v > .8 else (0, 0)

    def tower(self, im, t, unc, field):
        dx, dy = self.off
        c = {k: [v[0] + dx, v[1] + dy, v[2] + dx, v[3] + dy] if v and k != "tiles" else v for k, v in CAL["towers"][t].items()}
        if "idle_crown" in c and gold(im, c["idle_crown"]):
            self.hp[t], self.gone[t] = 1.0, 0  # king HP bar is hidden until the king is activated
        elif self.hp[t] and c["bar"] and gold(im, c["crown"]):  # a destroyed tower never comes back: its label is a misread
            fill, self.gone[t] = bar_fill(im, c["bar"], t.startswith("ally")), 0
            if fill is None:  # label visible but bar unreadable (effect over it) -> keep last value
                unc.append(field)
            else:
                self.hp[t] = fill
        else:  # label missing: destroyed, or briefly covered by an effect (a fallen king ends the match: always covered)
            self.gone[t] += 1
            if "king" not in t and self.gone[t] >= 3:
                self.hp[t] = 0.0
            else:
                unc.append(field)
        return self.hp[t]

    def units(self, im):
        """Troops on the frame via unit_types.read_units() -> [] when detection is off or badges.npz / unit_refs.npz is missing."""
        if not self.detect_units:
            return []
        try:
            return read_units(cv2.resize(im, (720, 1600), interpolation=cv2.INTER_AREA) if im.shape[:2] != (1600, 720) else im)
        except (OSError, KeyError, ValueError) as e:  # missing / unreadable reference files: keep extracting everything else
            self.detect_units = False
            warnings.warn(f"troop detection disabled, spatial_0..11 stay empty: {e!r}", RuntimeWarning, stacklevel=2)
            return []

    def __call__(self, im):
        """-> dict(spatial, glob, card_mask, tile_mask, uncertain, time_left, cards) or None if not in a match."""
        left = self.timer(im)
        if left is None:
            return None
        # Units without a badge (ours, undamaged) and unnamed ones are missing, so the troop channels stay flagged.
        unc = list(TROOP_FIELDS)
        g = np.zeros(20, np.float32)
        bar = crop(im, CAL["elixir_bar"]).astype(int).mean(0)
        on = np.flatnonzero((bar[:, 0] > bar[:, 1] + 50) & (bar[:, 2] > bar[:, 1] + 50))
        elixir = round((on.max() + 1) / len(bar) * 10) if len(on) else 0
        g[0] = elixir / 10
        # The timer runs down, then starts again for overtime (2:00 or less; a new match starts near 3:00).
        if self.overtime is None and self.left is not None and self.left <= 15 and self.left + 30 <= left <= 120:
            self.overtime = left
        self.left = left
        now = MATCH_S - left if self.overtime is None else MATCH_S + self.overtime - left  # seconds since the match began
        g[1] = np.clip(now / MATCH_S, 0, 1)
        g[3] = self.overtime is not None
        if left <= 60 or g[3]:  # rule-derived, on-screen indicator never calibrated
            g[2] = 1
            unc.append("global_2")
        unc.append("global_3")  # inferred from the timer restarting; the overtime screen itself was never recorded

        hand = [self.card(im, b) for b in CAL["hand_slots"]]
        names = [self.names[k] if k not in (None, EMPTY) else None for k in hand]  # a card can have several templates
        hand = [None if n and names.count(n) > 1 else k for k, n in zip(hand, names, strict=True)]  # no duplicates in a hand: one is a misread
        nxt = self.card(im, CAL["next_card"], hand=False)
        mask = np.array([1, 0, 0, 0, 0], np.uint8)
        for i, k in enumerate(hand):
            if k is None:
                g[4 + i] = -1
                unc += [f"global_{4 + i}", f"global_{8 + i}"]
            elif k == EMPTY:  # contract: id -1 -> cost 0, not playable
                g[4 + i] = -1
            elif self.names[k] not in LOCKED:  # a card is there but has no id: -1 is not the truth, so flag it
                g[4 + i] = -1
                unc += [f"global_{4 + i}", f"global_{8 + i}"]
            else:
                g[4 + i], g[8 + i] = LOCKED[self.names[k]], COST[self.names[k]] / 10
                mask[1 + i] = COST[self.names[k]] <= elixir
        g[12] = LOCKED.get(self.names[nxt], -1) if nxt is not None else -1
        if g[12] < 0:
            unc.append("global_12")
        for i, k in enumerate(hand):  # a known card leaving its slot = a play
            if k is None:
                continue
            name = "empty" if k == EMPTY else self.names[k]
            if self.slots[i] not in (None, "empty", name):
                self.last_play = now
            self.slots[i] = name
        g[19] = np.clip((now - self.last_play) / PLAY_NORM_S, 0, 1)

        self.off = self.shake(im)
        for i, t in enumerate(TOWERS):
            g[13 + i] = self.tower(im, t, unc, f"global_{13 + i}")

        sp = np.zeros((14, 16, 12), np.float32)
        for u in self.units(im):
            ch = channel(u)  # None = type unknown
            if ch is not None:  # x 0-18 tiles over 12 cols, y 0-32 tiles over 16 rows
                r_, c_ = min(int(u["y"] / 2), 15), min(int(u["x"] / 1.5), 11)
                sp[ch, r_, c_] = min(1.0, sp[ch, r_, c_] + u["hp"])
        ty, tx = np.arange(16) * 2 + 1.0, np.arange(12) * 1.5 + 0.75  # cell centres in tiles
        # Own side. The river is tiles 15-17 of 32, so row 8 (tiles 16-18) is half river, half land. It stays legal because
        # a tactical row needs both spatial rows: >= 18 would also ban row 9 and the bridge-front zone (tap centre = tile 18, land).
        sp[13] = (ty >= 17)[:, None]
        for i, t in enumerate(TOWERS):
            x0, y0, x1, y1 = CAL["towers"][t]["tiles"]
            cells = np.ix_((ty >= y0) & (ty <= y1), (tx >= x0) & (tx <= x1))
            sp[12][cells] = g[13 + i]
            if g[13 + i] > 0:
                sp[13][cells] = 0
        if min(g[16], g[17]) == 0:  # ponytail: enemy-side pocket after a tower falls is not modelled
            unc.append("spatial_13")
        if any(f"global_{i}" in unc for i in range(13, 19)):
            unc.append("spatial_12")
        # ASSUMPTION: the 8x12 tactical grid spans the whole arena (spells target the enemy side); legal = both rows legal
        tile = sp[13].reshape(8, 2, 12).min(1).astype(np.uint8)
        return dict(spatial=sp, glob=g, card_mask=mask, tile_mask=tile, uncertain=sorted(set(unc)), time_left=left,
                    cards=[None if k is None else "empty" if k == EMPTY else self.names[k] for k in hand + [nxt]])


def message(s, ts):
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    return {"schema_version": SCHEMA["version"], "timestamp_ms": int(ts), "source": "usb_phone",
            "spatial_grid_b64": b64(s["spatial"]), "global_vector": [float(v) for v in s["glob"]],
            "legal_card_mask": s["card_mask"].tolist(), "legal_tile_mask_b64": b64(s["tile_mask"])}


def contract_errors(msgs):
    """Team validator over vision_to_policy messages -> Counter of error texts (empty = all pass)."""
    bad = Counter()
    for m in msgs:
        try:
            validate_state_message(m)
        except ContractError as e:
            bad[str(e)] += 1
    return bad


def load(path):
    """Image file -> RGB, or None if it is missing or damaged."""
    im = cv2.imread(str(path))
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def overlay(im):
    o = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    H, W = o.shape[:2]
    P = lambda x, y: (int(x * W), int(y * H))
    def box(b, col, name):
        cv2.rectangle(o, P(*b[:2]), P(*b[2:]), col, 2)
        cv2.putText(o, name, (P(*b[:2])[0], P(*b[:2])[1] - 4), 0, W / 2200, col, 1, cv2.LINE_AA)
    x0, y0, x1, y1 = CAL["arena"]
    for r in range(17):
        tac = r % 2 == 0  # thick yellow = tactical 8x12, thin white = 16x12
        cv2.line(o, P(x0, y0 + (y1 - y0) * r / 16), P(x1, y0 + (y1 - y0) * r / 16), (0, 255, 255) if tac else (255, 255, 255), 2 if tac else 1)
    for c in range(13):
        cv2.line(o, P(x0 + (x1 - x0) * c / 12, y0), P(x0 + (x1 - x0) * c / 12, y1), (255, 255, 255), 1)
    box(CAL["timer_digits"], (0, 0, 255), "timer")
    box(CAL["elixir_bar"], (0, 255, 0), "elixir")
    box(CAL["next_card"], (0, 165, 255), "next")
    for i, b in enumerate(CAL["hand_slots"]):
        box(b, (0, 165, 255), f"slot{i}")
    for t, c in CAL["towers"].items():
        for k in ("bar", "idle_crown"):
            if c.get(k):
                box(c[k], (0, 0, 255), t)
    return o


MAX_MATCH_S = 330.0  # 3:00 + overtime + shootout fits well inside; counted from the first valid match frame
MISS_END = 10        # 5 s at 2 Hz without a readable timer = the match is over


def record_match(cap, out, max_s=MAX_MATCH_S, wait_s=None):
    """Record one match from an open capture into `out`. Waits (up to wait_s, forever if None) for the first valid
    match frame, then records for max_s from that frame, or until the timer has been gone for 5 s.
    -> (failing rows, ended_by_timeout, interrupted); failing rows is None when no match frame was seen."""
    out = Path(out)
    (out / "frames").mkdir(parents=True, exist_ok=False)
    from vision.tap_logger import TapLogger
    try:
        taps = TapLogger(out / "taps.jsonl")
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        taps = None
        print(f"WARNING recording without finger taps: {e}", flush=True)
    ex, rows, ms = Extractor(), [], []
    t0, tick, miss, started, timed_out, stopped = time.time(), 0, 0, None, False, False
    try:
        with open(out / "states.jsonl", "w", encoding="utf-8") as fj, open(out / "extraction_report.jsonl", "w", encoding="utf-8") as fr:
            while True:
                if started is not None and time.time() - started >= max_s:
                    timed_out = True
                    break
                if started is None and wait_s is not None and time.time() - t0 >= wait_s:
                    break
                if rows and miss >= MISS_END:
                    break
                time.sleep(max(0, t0 + tick * 0.5 - time.time()))
                tick += 1
                im, ts, stale = cap.get()
                a = time.time()
                s = ex(im) if im is not None else None
                if s is None:
                    miss += 1
                    continue
                miss = 0
                msg = message(s, ts)
                if bad := contract_errors([msg]):  # a bad state never reaches the files
                    print(f"skipped a state: {list(bad)}", flush=True)
                    continue
                if started is None:
                    started = time.time()  # the match clock starts at the first valid match frame
                ms.append((time.time() - a) * 1000)
                now = int(time.time() * 1000)
                cv2.imwrite(str(out / f"frames/{len(rows):04d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                fj.write(json.dumps(msg) + "\n")
                fr.write(json.dumps({"i": len(rows), "decision_ms": now, "frame_ms": ts, "stale": bool(stale), "time_left_s": s["time_left"],
                                     "cards": s["cards"], "uncertain_fields": s["uncertain"]}) + "\n")
                rows.append((s["spatial"], s["glob"], s["card_mask"], s["tile_mask"], ts, stale))
    except KeyboardInterrupt:
        stopped = True  # keep what was recorded
    finally:
        if taps:
            taps.close()
    if not rows:
        return None, False, stopped
    print(f"finger lifts logged: {taps.count if taps else 'none, see the warning above'}")
    print(f"extract_p95={np.percentile(ms, 95):.1f}ms")
    return save(out, rows), timed_out, stopped


def live(out, max_s=MAX_MATCH_S):
    from vision.phone_capture import PhoneCapture
    cap = PhoneCapture()
    try:
        bad, _, _ = record_match(cap, out, max_s, wait_s=max_s)
    finally:
        cap.close()
    if bad is None:
        sys.exit("no match frames seen")
    return bad


def live_batch(root, max_s=MAX_MATCH_S, max_matches=None):
    """Record consecutive matches into root/match_0001, match_0002, ... on one capture, until Ctrl+C (or max_matches).
    -> total failing rows."""
    from vision.phone_capture import PhoneCapture
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    n = sum(1 for p in root.glob("match_*") if p.is_dir())  # continue after earlier matches instead of overwriting
    cap, total, done, probe = PhoneCapture(), 0, 0, Extractor(detect_units=False)
    try:
        while max_matches is None or done < max_matches:
            n += 1
            d = root / f"match_{n:04d}"
            print(f"[batch] waiting for match {n} -> {d}", flush=True)
            bad, timed_out, stopped = record_match(cap, d, max_s)
            if bad is None:  # interrupted before any match frame: drop the empty directory
                shutil.rmtree(d, ignore_errors=True)
                n -= 1
                if stopped:
                    break
                continue
            done, total = done + 1, total + bad
            print(f"[batch] match {n} saved, {bad} failing rows", flush=True)
            if stopped:
                break
            if timed_out:  # still inside the same match: wait for it to end before the next one starts
                miss = 0
                while miss < MISS_END:
                    time.sleep(0.5)
                    im, _, _ = cap.get()
                    miss = 0 if im is not None and probe.timer(im) is not None else miss + 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.close()
    print(f"[batch] {done} matches recorded under {root}, {total} failing rows", flush=True)
    return total


def save(out, rows):
    """Write states.npz and check every row against the contract -> number of failing rows."""
    sp, g, cm, tm, ts, stale = map(np.stack, zip(*rows, strict=True))
    np.savez_compressed(out / "states.npz", spatial_grid=sp, global_vector=g, legal_card_mask=cm, legal_tile_mask=tm, timestamps=ts)
    keys = ("spatial", "glob", "card_mask", "tile_mask")
    bad = contract_errors(message(dict(zip(keys, r[:4], strict=True)), r[4]) for r in rows)
    n = sum(bad.values())
    print(f"rows={len(rows)} contract_pass={len(rows) - n}/{len(rows)} span={(ts[-1] - ts[0]) / 1000:.1f}s "
          f"unique_frames={len(set(ts))} stale={stale.sum()}")
    for e, c in bad.most_common():
        print(f"  CONTRACT FAIL x{c}: {e}")
    return n


def replay(out):
    """Re-extract a finished recording from its saved frames, keeping the original timestamps.
    Unreadable frames leave all three per-row files; their report lines wait in dropped.jsonl and are retried next time."""
    out, ex, rows, rep, dropped = Path(out), Extractor(), [], [], []
    old = []
    for fname in ("extraction_report.jsonl", "dropped.jsonl"):
        fpath = out / fname
        if fpath.exists():
            with open(fpath, encoding="utf-8") as fh:
                old.extend(json.loads(line) for line in fh)
    for r in sorted(old, key=lambda r: r["i"]):
        im = load(out / f"frames/{r['i']:04d}.png")
        s = ex(im) if im is not None else None
        if s is None:
            dropped.append(r)
            continue
        rep.append(r | dict(time_left_s=s["time_left"], cards=s["cards"], uncertain_fields=s["uncertain"], re_extracted=True))
        rows.append((s, r["frame_ms"], r["stale"]))
    if not rows:
        sys.exit("no readable match frames; files left as they were")
    if dropped:
        print(f"dropped {len(dropped)} unreadable frames: {[r['i'] for r in dropped]}")
    lines = lambda rs: "".join(json.dumps(r) + "\n" for r in rs)
    (out / "dropped.jsonl").write_text(lines(dropped), encoding="utf-8")
    (out / "extraction_report.jsonl").write_text(lines(rep), encoding="utf-8")
    (out / "states.jsonl").write_text(lines(message(s, t) for s, t, _ in rows), encoding="utf-8")
    return save(out, [(s["spatial"], s["glob"], s["card_mask"], s["tile_mask"], t, st) for s, t, st in rows])


if __name__ == "__main__":
    if sys.argv[1] == "live" and len(sys.argv) > 2 and sys.argv[2] == "--batch":
        if len(sys.argv) < 4:
            sys.exit("usage: state_extractor.py live --batch OUT_ROOT [max_seconds]")
        sys.exit(live_batch(sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else MAX_MATCH_S) > 0)
    elif sys.argv[1] == "live":
        sys.exit(live(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else MAX_MATCH_S) > 0)
    elif sys.argv[1] == "replay":
        sys.exit(replay(sys.argv[2]) > 0)
    else:
        im = load(sys.argv[2])
        if im is None:
            sys.exit(f"cannot read {sys.argv[2]}")
        cv2.imwrite(sys.argv[3], overlay(im))
