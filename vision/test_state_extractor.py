"""Ground truth read by eye from Training Camp recordings. Run: python3 -m pytest vision
fixtures/ holds seven frames blacked out except for the boxes the readers use (no player names), so a fresh clone is tested too.
The full recordings show the player account and are not committed; tests that need them skip."""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pytest
sys.path.insert(0, str(Path(__file__).parent))
import adb_executor
import state_extractor
from adb_executor import from_message, refusal, taps
from contracts.validators import SCHEMA, ContractError
from state_extractor import CAL, LOCKED, Extractor, bar_fill, contract_errors, load, message, replay

HERE = Path(__file__).parent
STORE = HERE.parent / "data/dataset_store"
SLOW, CARDS = STORE / "phone_live_sample_000_slow/frames", STORE / "phone_live_sample_000_cards/frames"
STEP10 = HERE / "debug/step_10_match.png"
FIX = {int(p.stem[-4:]): p for p in sorted((HERE / "fixtures").glob("cards_*.png"))}
needs = lambda p: pytest.mark.skipif(not p.exists(), reason=f"recording not on this machine: {p.relative_to(HERE.parent)}")
TIMES = {2: "2:27", 6: "2:25", 10: "2:23", 14: "2:21", 19: "2:19", 23: "2:17", 27: "2:15", 31: "2:13", 35: "2:10", 39: "2:09",
         43: "2:07", 47: "2:05", 51: "2:03", 55: "2:01", 59: "1:59", 63: "1:56", 68: "1:54", 72: "1:52", 76: "1:50", 80: "1:48",
         84: "1:46", 89: "1:44", 93: "1:42", 97: "1:39", 102: "1:37", 106: "1:35", 110: "1:33", 114: None, 119: None}

# Second recording: cards played by hand, towers under fire, camera shake.
g, d, m, t, k, l, v, T, e = "goblin_barrel", "baby_dragon", "mini_pekka", "dart_goblin", "knight", "the_log", "valkyrie", "tesla", "empty"
hands = {0: [g, d, m, t, k], 31: [g, d, m, t, k], 37: [k, d, m, t, T], 40: [k, e, m, t, T], 42: [k, e, m, e, T], 51: [k, T, m, v, l],
         54: [e, T, m, v, l], 57: [l, T, m, v, g], 65: [e, T, m, v, g], 76: [g, T, m, v, d], 83: [e, T, m, v, d], 95: [d, T, m, v, t], 108: [d, T, t, v, k]}
elixir = {0: 8, 31: 10, 35: 7, 37: 7, 40: 3, 42: 1, 45: 1, 51: 2, 54: 0, 57: 1, 65: 0, 76: 2, 79: 2, 83: 0, 92: 2, 108: 1}
left = {73: 2021, 75: 1870, 76: 1457, 77: 1306, 78: 1155, 79: 591, 81: 289}
right = {75: 2172, 76: 1648, 78: 1454, 79: 1319, 80: 1125, 81: 990, 82: 796, 83: 661, 84: 467, 85: 332, 86: 138, 87: 3}
king = {85: 5304, 96: 4725, 99: 4121, 103: 2930, 106: 1884}


def check_cards_frame(i, s):
    if i in hands: assert s["cards"] == hands[i], (i, s["cards"])
    if i in elixir: assert round(s["glob"][0] * 10) == elixir[i], (i, s["glob"][0])
    for j, truth, top in ((13, left, 2172), (14, right, 2172), (15, king, 5304)):
        if i in truth: assert abs(s["glob"][j] - truth[i] / top) < .035, (i, j, s["glob"][j], truth[i] / top)


def states():
    ex = Extractor()
    return {i: ex(load(p)) for i, p in FIX.items()}


def test_fixtures():
    S = states()
    assert list(S) == [0, 42, 51, 76, 83, 106]
    assert [s["time_left"] for s in S.values()] == [174, 154, 149, 136, 133, 121]
    for i, s in S.items():
        check_cards_frame(i, s)


def test_greyed_cards_read_the_same():
    im = load(FIX[0])  # all five cards in colour at 8 elixir: grey them out and lay a half-height recharge wipe over the lower part
    H, W = im.shape[:2]
    for b in adb_executor.CAL["hand_slots"] + [adb_executor.CAL["next_card"]]:
        x0, y0, x1, y1 = int(b[0] * W), int((b[1] - .02) * H), int(b[2] * W), int(b[3] * H)
        c = im[y0:y1, x0:x1].astype(np.float32) @ np.float32([.299, .587, .114])
        c = (c - c.mean()) * .55 + c.mean()
        c[len(c) // 2:] = .65 * c[len(c) // 2:] + .35 * 255
        im[y0:y1, x0:x1] = np.clip(c, 0, 255)[..., None].astype(np.uint8)
    assert Extractor()(im)["cards"] == hands[0]


def test_out_of_deck_cards_are_uncertain_and_unplayable():
    s = states()[51]  # knight, tesla, mini_pekka, valkyrie, next the_log; 2 elixir
    assert s["glob"][4:8].tolist() == [0, -1, -1, 4] and np.allclose(s["glob"][8:12], [.3, 0, 0, .4]) and s["glob"][12] == -1
    assert {"global_5", "global_6", "global_9", "global_10", "global_12"} <= set(s["uncertain"])
    assert not {"global_4", "global_7", "global_8", "global_11"} & set(s["uncertain"])
    assert s["card_mask"].tolist() == [1, 0, 0, 0, 0]
    empty = states()[42]  # slots 1 and 3 are really empty: -1 is a reading, not a doubt
    assert not {"global_5", "global_7"} & set(empty["uncertain"])


def test_same_card_in_two_slots_is_unreadable():
    im = load(HERE / "fixtures/locked_0020.png")  # knight, archers, musketeer, fireball at 10 elixir
    H, W = im.shape[:2]
    a, b = ([int(v * (H if i % 2 else W)) for i, v in enumerate(adb_executor.CAL["hand_slots"][j])] for j in (0, 2))
    up = int(.02 * H)  # the reader also looks slightly above the slot
    w, h = min(a[2] - a[0], b[2] - b[0]), min(a[3] - a[1], b[3] - b[1]) + up
    im = im.copy()
    im[b[1] - up:b[1] - up + h, b[0]:b[0] + w] = im[a[1] - up:a[1] - up + h, a[0]:a[0] + w]
    s = Extractor()(im)
    assert s["cards"][:4] == [None, "archers", None, "fireball"] and s["card_mask"].tolist() == [1, 0, 1, 0, 1]
    assert {"global_4", "global_6", "global_8", "global_10"} <= set(s["uncertain"])
    assert not contract_errors([message(s, 0)])


def test_same_card_read_by_two_different_templates_is_unreadable():
    im, ex = load(HERE / "fixtures/locked_0020.png"), Extractor()
    two = [i for i, n in enumerate(ex.names) if n == "knight"][:2]
    assert len(two) == 2 and two[0] != two[1]
    picks = iter([two[0], ex.names.index("archers"), two[1], ex.names.index("fireball"), None])
    ex.card = lambda *a, **k: next(picks)
    s = ex(im)
    assert s["cards"][:4] == [None, "archers", None, "fireball"] and not contract_errors([message(s, 0)])


def test_spell_flash_past_the_fill_is_not_hp():
    """A white or ice-blue spell flash over the empty track must not extend a damaged bar: same reading, or None."""
    for name, t, hp in (("units_0046", "ally_left", .443), ("cards_0106", "ally_king", .355)):  # blue fill; white hit flash
        im, box = load(HERE / f"fixtures/{name}.png"), CAL["towers"][t]["bar"]
        H, W = im.shape[:2]
        assert abs(bar_fill(im, box, True) - hp) < .035  # the genuine hit flash (whole fill white) still reads
        x0, x1, y0, y1 = int(box[0] * W), int(box[2] * W), int(box[1] * H) - 3, int(box[3] * H) + 3
        for col, spans in (((255, 255, 255), ((.6, .9), (.8, 1))), ((180, 220, 255), ((.6, .9), (.8, 1)))):  # flash apart from the fill
            for a, b in spans:
                fl = im.copy()
                fl[y0:y1, x0 + int(a * (x1 - x0)):x0 + int(b * (x1 - x0))] = col
                v = bar_fill(fl, box, True)
                assert v is None or abs(v - hp) < .035, (name, col, a, b, v)


def test_overtime():
    im, ex = load(HERE / "fixtures/locked_0020.png"), Extractor()
    def at(*times):
        for t in times:
            ex.timer = lambda _: t
            s = ex(im)
            assert not contract_errors([message(s, 0)])
        return [round(float(v), 3) for v in s["glob"][1:4]]
    assert at(170, 100) == [round(80 / 180, 3), 0, 0] and at(45) == [.75, 1, 0]
    assert at(2, 119) == [1, 1, 1] and at(118, 30, 1) == [1, 1, 1]  # time never runs backwards
    ex.last_play = 180 + 119 - 60  # played with 1:00 left in overtime
    at(57)
    assert round(float(ex(im)["glob"][19]), 3) == .3
    ex = Extractor()
    assert at(40, 100)[2] == 0  # a timer jump from well above zero is a misread, not overtime


def test_team_validator():
    S = states()
    assert not contract_errors(message(s, 0) for s in S.values())
    assert [i for i, s in S.items() if s["glob"][12] == -1] == [42, 51, 76, 83]  # next card is off-deck there


def test_locked_deck_frame():
    s = Extractor()(load(HERE / "fixtures/locked_0020.png"))  # third recording, hand and next card all from the locked deck
    assert s["cards"] == ["knight", "archers", "musketeer", "fireball", "arrows"] and s["time_left"] == 163
    assert s["glob"][4:8].tolist() == [0, 1, 3, 6] and s["glob"][12] == 7 and s["card_mask"].tolist() == [1] * 5
    assert not contract_errors([message(s, 0)])


def test_locked_deck_has_templates():
    assert set(LOCKED) <= set(Extractor().names)


def test_tactical_legality():
    tile = states()[0]["tile_mask"]
    assert not tile[:4].any() and tile[4].all() and tile[5].all()


def test_unreadable_frames(tmp_path):
    assert load(tmp_path / "none.png") is None and Extractor()(np.zeros((1600, 720, 3), np.uint8)) is None
    (tmp_path / "frames").mkdir()
    rows = [dict(i=i, frame_ms=1000 + 500 * i, stale=False) for i in range(4)]
    (tmp_path / "extraction_report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    good, frame = FIX[0].read_bytes(), lambda i: tmp_path / f"frames/{i:04d}.png"
    frame(0).write_bytes(good)
    frame(1).write_bytes(b"broken")
    cv2.imwrite(str(frame(2)), np.zeros((1600, 720, 3), np.uint8))  # no timer
    frame(3).write_bytes(good)
    read = lambda f: [json.loads(l) for l in open(tmp_path / f)]

    def check(want):
        replay(tmp_path)
        assert [r["i"] for r in read("extraction_report.jsonl")] == want
        ts = [1000 + 500 * i for i in want]
        assert [m["timestamp_ms"] for m in read("states.jsonl")] == ts == np.load(tmp_path / "states.npz")["timestamps"].tolist()
        assert [r["i"] for r in read("dropped.jsonl")] == [i for i in range(4) if i not in want]
    check([0, 3])
    frame(1).write_bytes(good)  # a repaired frame comes back, in order
    check([0, 1, 3])


def tower_hp(monkeypatch, t, frames):
    """Feed one tower a sequence of (visible label: 'crown' / 'idle_crown' / None, bar reading) -> [(hp, flagged)]."""
    ex, box, out = Extractor(), state_extractor.CAL["towers"][t], []
    ex.off = (0, 0)
    for label, fill in frames:
        monkeypatch.setattr(state_extractor, "gold", lambda im, b: label is not None and b == box[label])
        monkeypatch.setattr(state_extractor, "bar_fill", lambda im, b, ally: fill)
        unc = []
        out.append((ex.tower(None, t, unc, "f"), unc == ["f"]))
    return out


def test_covered_tower_label_keeps_the_last_value(monkeypatch):
    seen = tower_hp(monkeypatch, "ally_right", [("crown", .7), (None, 0), (None, 0), ("crown", None), ("crown", .65)])
    assert seen == [(.7, False), (.7, True), (.7, True), (.7, True), (.65, False)]


def test_king_is_never_read_as_destroyed(monkeypatch):
    # a fallen king ends the match, so a king label missing for many frames is covered, not gone
    for t in ("ally_king", "enemy_king"):
        seen = tower_hp(monkeypatch, t, [("idle_crown", 0)] + [(None, 0)] * 5)
        assert seen == [(1, False)] + [(1, True)] * 5, (t, seen)
    assert tower_hp(monkeypatch, "ally_king", [("crown", .6)] + [(None, 0)] * 4)[-1] == (.6, True)


def test_destroyed_tower_stays_destroyed(monkeypatch):
    seen = tower_hp(monkeypatch, "enemy_left", [("crown", .3)] + [(None, 0)] * 3 + [("crown", .4), ("crown", None), (None, 0)])
    assert [hp for hp, _ in seen] == [.3, .3, .3, 0, 0, 0, 0] and not any(f for _, f in seen[3:])


def test_executor_taps():
    assert taps(0, 0, 0, 1080, 2408) == [] and taps(1, 0, 0, 1080, 2408)[0] != taps(4, 0, 0, 1080, 2408)[0]
    assert taps(1, 0, 0, 1080, 2408)[1][1] < taps(1, 7, 0, 1080, 2408)[1][1]  # first index is the row
    assert taps(1, 0, 0, 1080, 2408)[1][0] < taps(1, 0, 11, 1080, 2408)[1][0]
    with pytest.raises(ValueError):
        taps(1, 8, 0, 1080, 2408)


def test_executor_message():
    m = dict(schema_version=SCHEMA["version"], timestamp_ms=1, action_card_slot=2, action_zone_xy=[5, 11], heatmap_8x12=[[0.0] * 12] * 8,
             top3_plays=[], win_prob=.5, est_enemy_elixir=5.0, inference_ms=1.0)
    assert from_message(m) == from_message(json.dumps(m)) == (2, 5, 11)
    for bad in ({"action_card_slot": 5}, {"action_zone_xy": [11, 5]}):
        with pytest.raises(ContractError):
            from_message(m | bad)


def test_executor_refuses_illegal():
    S = states()
    assert "no match" in refusal(None, 1, 5, 5)
    assert refusal(S[51], 0, 0, 0) is None
    assert "not affordable" in refusal(S[51], 1, 5, 5)   # knight costs 3, elixir is 2
    assert "locked-deck" in refusal(S[51], 2, 5, 5)      # tesla
    assert "empty" in refusal(S[42], 2, 5, 5)
    rich = S[51] | {"card_mask": np.ones(5, np.uint8)}
    assert refusal(rich, 1, 5, 5) is None and "not legal" in refusal(rich, 1, 2, 5)
    assert refusal(rich | {"cards": ["fireball"] * 5}, 1, 2, 5) is None  # spells go anywhere


def test_screen_size_errors_are_clear(monkeypatch):
    def adb(out="", err="", code=0):
        monkeypatch.setattr(adb_executor.subprocess, "run", lambda *a, **k: adb_executor.subprocess.CompletedProcess(a, code, out, err))
        return adb_executor.screen_size
    assert adb("Physical size: 1080x2408\n")() == (1080, 2408)
    assert adb("Physical size: 1080x2408\nOverride size: 720x1605\n")() == (720, 1605)
    for args, text in ((("", "error: no devices/emulators found", 1), "no devices"), (("Physical size: 2408x1080",), "recalibrate"),
                       (("Physical size: 1080x1920",), "recalibrate"), (("",), "no screen size")):
        with pytest.raises(RuntimeError, match=text):
            adb(*args)()
    monkeypatch.setattr(adb_executor.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    with pytest.raises(RuntimeError, match="not installed"):
        adb_executor.screen_size()


def test_live_check_works_when_imported_as_a_package():
    # in a new process: this file puts vision/ on the path, which would hide a bare import
    code = ("import subprocess, pathlib; from vision import adb_executor as a\n"
            "png = pathlib.Path('vision/fixtures/locked_0020.png').read_bytes()\n"
            "a.subprocess.run = lambda *x, **k: subprocess.CompletedProcess(x, 0, png)\n"
            "print(a.fresh_state()['cards'][0])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=HERE.parent)
    assert r.returncode == 0 and r.stdout.strip() in LOCKED, r.stderr


def test_live_never_taps_when_refused(monkeypatch):
    calls = []
    monkeypatch.setattr(adb_executor, "fresh_state", lambda: None)
    monkeypatch.setattr(adb_executor, "screen_size", lambda: (1080, 2408))
    monkeypatch.setattr(adb_executor.subprocess, "run", lambda *a, **k: calls.append(a))
    for argv in (["--live", "1", "5", "5"], ["1", "5", "5"]):  # refused; no mode given
        monkeypatch.setattr(sys, "argv", ["adb_executor.py", *argv])
        with pytest.raises(SystemExit):
            adb_executor.main()
    assert not calls


@needs(SLOW)
def test_slow_recording():
    ex, S = Extractor(), {}
    for i, t in TIMES.items():
        S[i] = s = ex(cv2.resize(load(SLOW / f"{i:04d}.png"), (720, 1600), interpolation=cv2.INTER_AREA))
        want = t and int(t[0]) * 60 + int(t[2:])
        assert (s and s["time_left"]) == want, (i, t, s and s["time_left"])
    g = lambda i, k: S[i]["glob"][k]
    assert all(s["cards"] == ["knight", "the_log", "dart_goblin", "valkyrie", "baby_dragon"] for s in S.values() if s)
    assert abs(g(2, 13) - 185 / 2172) < .04 and abs(g(19, 13) - 50 / 2172) < .04 and g(51, 13) == 0   # ally left falls
    assert g(84, 14) > .97 and g(2, 15) == 1 and abs(g(102, 15) / g(51, 15) - 4165 / 4899) < .03       # right, king
    assert all(g(i, k) > .97 for i in (2, 51, 97) for k in (16, 17, 18)) and g(2, 0) == 1
    assert S[2]["card_mask"].tolist() == [1, 1, 0, 0, 1]
    assert all("next_card_id" in e for e in contract_errors(message(s, 0) for s in S.values() if s))


@needs(CARDS)
def test_cards_recording():
    ex, plays = Extractor(), []
    for i in range(109):
        before = ex.last_play
        s = ex(load(CARDS / f"{i:04d}.png"))
        if ex.last_play != before: plays.append(i)
        check_cards_frame(i, s)
    assert plays == [32, 38, 41, 53, 65, 81, 103], plays


@needs(STEP10)
def test_second_known_elixir():
    s = Extractor()(load(STEP10))
    assert s["time_left"] == 171 and abs(s["glob"][0] - .9) < 1e-6


def test_partial_hit_flash_keeps_tower_hp_current():
    """A tower under fire: HP drops and the right part of the fill flashes white, inside the bar only. That is a real
    reading, not a spell flash: dropping it leaves the previous HP for a frame (the shift test_cards_recording saw at
    frame 82 of the cards recording, which is not in git)."""
    im, box = load(HERE / "fixtures/units_0046.png"), CAL["towers"]["ally_left"]["bar"]  # ally_left at hp .443
    H, W = im.shape[:2]
    x0, x1, y0, y1 = int(box[0] * W), int(box[2] * W), int(box[1] * H), int(box[3] * H) + 1
    end, new = x0 + int(.443 * (x1 - x0)) + 2, x0 + int(.38 * (x1 - x0))
    hit = im.copy()
    hit[y0:y1, new:end] = (65, 80, 113)  # HP falls to .38: that part of the bar is empty track now
    hit[y0:y1, new - int(.4 * (new - x0)):new] = 255  # and the right 40% of what is left flashes white
    ex, unc = Extractor(), []
    ex.off = (0, 0)  # this frame has no readable timer, so drive the tower bookkeeping directly
    assert abs(ex.tower(im, "ally_left", unc, "global_13") - .443) < .035
    hp = ex.tower(hit, "ally_left", unc, "global_13")
    assert abs(hp - .38) < .035 and not unc, (hp, unc)


def test_named_units_fill_their_troop_channel():
    f = STORE / "phone_live_sample_002/frames/0090.png"  # bowler, rascals: named enemy units
    if not f.exists():
        pytest.skip(f"recording not on this machine: {f}")
    s = Extractor()(load(f))
    assert s["spatial"][6:12].sum() > 0 and s["spatial"][:12].max() <= 1 and not contract_errors([message(s, 0)])
