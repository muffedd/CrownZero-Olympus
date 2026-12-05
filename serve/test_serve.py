"""python -m pytest serve/test_serve.py -q   (no phone needed)"""
import asyncio
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from contracts.validators import mock_state_frame, validate_action_message, validate_state_message
from serve import orchestrator as orch

torch = pytest.importorskip("torch")
from serve.policy_server import Policy, legality, run  # noqa: E402


class StandIn(torch.nn.Module):
    """Not a policy: returns fixed logits (plus the stack's frame means, to inspect stacking)."""

    def __init__(self, card, zone):
        super().__init__()
        self.card = torch.nn.Parameter(torch.tensor(card).float())
        self.zone = torch.nn.Parameter(torch.tensor(zone).float())

    def forward(self, spatial: torch.Tensor, glob: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"card_logits": self.card[None], "zone_logits": self.zone[None],
                "win_logit": glob[:, 0], "enemy_elixir": spatial.sum((1, 2, 3)) * 0 + 4}


@pytest.fixture
def make_policy(tmp_path):
    def make(card=(0, 1, 2, 3, 4), zone=None):
        zone = np.arange(96)[::-1].copy() if zone is None else zone  # likes the enemy corner, illegal for troops
        torch.jit.script(StandIn(card, zone)).save(str(tmp_path / "p.pt"))
        return Policy(tmp_path / "p.pt")
    return make


def frame(hand=(0, 2, 6, -1), elixir=1.0, tiles=None, **kw):
    f = mock_state_frame(0)
    costs = [0 if c < 0 else (3, 3, 5, 4, 4, 3, 4, 3)[c] / 10 for c in hand]
    g = f.global_vector.copy()
    g[0], g[4:8], g[8:12] = elixir, hand, costs
    mask = np.array([1] + [int(c >= 0 and k <= elixir) for c, k in zip(hand, costs)], np.uint8)
    d = dict(f.__dict__, global_vector=g, legal_card_mask=mask)
    if tiles is not None:
        d["legal_tile_mask"] = tiles
    return type(f)(**{**d, **kw})


class AsTuple(torch.nn.Module):
    def __init__(self, net, n: int = 4):
        super().__init__()
        self.net, self.n = net, n

    def forward(self, spatial: torch.Tensor, glob: torch.Tensor):
        o = self.net(spatial, glob)
        # win_logit and enemy_elixir as [1,1], the shape ml/model.py returns
        return (o["card_logits"], o["zone_logits"], o["win_logit"][None], o["enemy_elixir"][None])[:self.n]


def test_tuple_and_dict_models_act_alike(tmp_path):
    net, acts = StandIn((0, 1, 2, 3, 4), np.arange(96)[::-1].copy()), []
    zeros = torch.zeros(1, 56, 16, 12), torch.zeros(1, 20)
    for name, m in (("dict", torch.jit.script(net)), ("tuple", torch.jit.trace(AsTuple(net), zeros))):
        m.save(str(tmp_path / name))
        acts.append({**Policy(tmp_path / name).act(frame()), "inference_ms": 0})
    assert acts[0] == acts[1] and acts[0]["action_card_slot"] == 3
    torch.jit.trace(AsTuple(net, 3), zeros).save(str(tmp_path / "short"))
    with pytest.raises(ValueError, match="3 outputs, expected 4"):
        Policy(tmp_path / "short")


def test_only_legal_plays(make_policy):
    p = make_policy()
    a = p.act(frame())  # slot 4 is empty, so the spell in slot 3 wins and may target the enemy corner
    assert (a["action_card_slot"], a["action_zone_xy"]) == (3, [0, 0])
    a = p.act(frame(hand=(0, 2, 1, -1)))  # troop: first legal tile is row 4, [row, col] order
    assert (a["action_card_slot"], a["action_zone_xy"]) == (3, [4, 0])
    assert np.array(a["heatmap_8x12"])[:4].sum() == 0 and abs(np.sum(a["heatmap_8x12"]) - 1) < 1e-6
    assert p.act(frame(elixir=0.0))["action_card_slot"] == 0 and p.act(frame(elixir=0.0))["top3_plays"] == []
    blocked = np.zeros((8, 12), np.uint8)
    assert p.act(frame(hand=(0, 2, 1, 3), tiles=blocked))["action_card_slot"] == 0  # no tile = troop unplayable
    cards, zones = legality(frame(tiles=blocked))
    assert cards.tolist() == [True, False, False, True, False] and zones[3].all()
    assert p.act(frame())["inference_ms"] > 0


def test_per_card_zone_logits(make_policy):
    zone = np.zeros((5, 96))
    zone[3, 95] = 9
    assert make_policy(zone=zone).act(frame())["action_zone_xy"] == [7, 11]


def test_frame_stack_resets_between_matches(make_policy):
    p = make_policy()
    sp = [np.full((14, 16, 12), i, np.float32) for i in range(9)]
    ids = lambda: [int(f[0, 0, 0]) for f in p.frames]
    def at(i, t, **kw):
        g = frame().global_vector.copy()
        g[1] = t
        p.act(frame(spatial_grid=sp[i], global_vector=g, **kw))
        return ids()
    assert at(1, .5, timestamp_ms=0) == [1, 1, 1, 1]
    assert at(2, .5, timestamp_ms=500) == [1, 1, 1, 2]                # oldest first
    assert at(3, .1, timestamp_ms=1000) == [3, 3, 3, 3]               # match clock restarted
    assert at(4, .1, timestamp_ms=1500, source="usb_phone") == [4] * 4  # source switched
    assert at(5, .1, timestamp_ms=9000, source="usb_phone") == [5] * 4  # long gap


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeSource:
    in_match = True
    log: list = []

    def __init__(self, live, name="usb_phone"):
        self.name, self.n = name, 0

    def read(self):
        self.n += 1
        if self.n == 2:
            raise TimeoutError("frame dropped")
        f = mock_state_frame(20)
        return orch.encode_state_message(type(f)(**dict(f.__dict__, timestamp_ms=int(time.time() * 1000), source=self.name)))

    def act(self, action):
        if action:
            validate_action_message(action)
        self.log.append((self.name, self.n, action and action["action_card_slot"]))
        return bool(action and action["action_card_slot"])

    def close(self):
        self.log.append((self.name, "closed"))


def serve_for(make_policy, sources, start, seconds, during=None):
    """Policy server + orchestrator over real sockets -> (orchestrator, states the UI would see)."""
    async def go():
        sp, ap, seen = free_port(), free_port(), []
        o = orch.Orchestrator(start, sources=sources, port=sp, action_url=f"ws://127.0.0.1:{ap}")
        tasks = [asyncio.create_task(run(make_policy(), f"ws://127.0.0.1:{sp}", port=ap)), asyncio.create_task(o.run())]
        await asyncio.sleep(1)

        async def ui():
            async with orch.connect(f"ws://127.0.0.1:{sp}") as ws:
                async for raw in ws:
                    seen.append(validate_state_message(raw))
        tasks.append(asyncio.create_task(ui()))
        if during:
            await during(sp)
        await asyncio.sleep(seconds)
        assert not any(t.done() for t in tasks), [t for t in tasks if t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return o, seen
    return asyncio.run(go())


def test_loop_and_one_click_switch(make_policy):
    FakeSource.log = log = []

    async def click(port):
        await asyncio.sleep(1)
        async with orch.connect(f"ws://127.0.0.1:{port}") as ws:
            await ws.send("garbage")
            await ws.send(json.dumps({"source": "nonsense"}))
        await orch.switch("local_sim", port)

    sources = {"usb_phone": FakeSource, "local_sim": lambda live: FakeSource(live, "local_sim")}
    o, seen = serve_for(make_policy, sources, "usb_phone", 2, click)
    cut = log.index(("usb_phone", "closed"))
    assert {e[0] for e in log[:cut]} == {"usb_phone"} and {e[0] for e in log[cut + 1:]} == {"local_sim"}
    assert ("usb_phone", 2) not in {e[:2] for e in log}  # the dropped frame was published as stale, never acted on
    assert o.plays > 2 and {f.source for f in seen} == {"usb_phone", "local_sim"}


def test_real_simulator(make_policy):
    pytest.importorskip("royalesim")
    o, seen = serve_for(make_policy, {"local_sim": orch.SimSource}, "local_sim", 6)
    assert o.plays >= 1 and len(seen) >= 10
    assert seen[-1].global_vector[1] > seen[0].global_vector[1]


def test_phone_taps_are_dry_by_default_and_refused_when_illegal(make_policy, monkeypatch, capsys):
    from vision import adb_executor
    ran = []
    monkeypatch.setattr(orch.subprocess, "run", lambda cmd, **k: ran.append(cmd))
    f = frame()
    state = {"cards": ["knight", "giant", "fireball", "empty", "arrows"], "uncertain": [], "card_mask": f.legal_card_mask,
             "tile_mask": f.legal_tile_mask, "glob": f.global_vector, "time_left": 100}
    phone = orch.PhoneSource.__new__(orch.PhoneSource)
    vars(phone).update(executor=adb_executor, screen=(1080, 2408), live=False, state=state)
    act = make_policy().act(f)
    assert phone.act(act) and not ran and "DRY-RUN" in capsys.readouterr().out
    phone.live = True
    assert not phone.act({**act, "action_card_slot": 4}) and not ran  # empty slot
    assert not phone.act({**act, "action_card_slot": 1, "action_zone_xy": [0, 0]}) and not ran  # troop on the enemy side
    assert not phone.act({**act, "action_card_slot": 0}) and not phone.act(None) and not ran
    assert phone.act(act) and len(ran) == 1


def test_phone_source_drops_stale_and_non_match_frames():
    phone = orch.PhoneSource.__new__(orch.PhoneSource)
    vars(phone).update(cap=SimpleNamespace(get=lambda timeout: (None, 0, True)), misses=0, in_match=True)
    with pytest.raises(TimeoutError):
        phone.read()
    phone.cap.get = lambda timeout: ("menu", 1, False)
    phone.ex, phone.new_extractor = lambda im: None, lambda: "fresh"
    for _ in range(10):
        assert phone.read() == {} and not phone.in_match
        ex, phone.ex = phone.ex, (lambda im: None)
    assert ex == "fresh"


def test_new_match_starts_clean_without_a_long_menu():
    phone = orch.PhoneSource.__new__(orch.PhoneSource)
    made = []

    def new():
        made.append(1)
        return lambda im: {"time_left": im, "reader": len(made)}
    vars(phone).update(cap=SimpleNamespace(get=lambda timeout: (phone.im, 1, False)), misses=0, in_match=True, new_extractor=new,
                       ex=new(), message=lambda s, ts: s)
    seen = []
    for phone.im in (170, 3, 119, 60, 178, 177):  # match, overtime (the timer restarts at 2:00 or less), next match
        seen.append(phone.read()["reader"])
    assert seen == [1, 1, 1, 1, 2, 2]
    for phone.im in (250, 176):  # a timer above the match length (OCR misread, e.g. 4:10) is not a new match
        seen.append(phone.read()["reader"])
    assert seen[-2:] == [2, 2]


def test_phone_plugged_in_late_is_picked_up(make_policy, monkeypatch):
    monkeypatch.setattr(orch, "RETRY_S", .2, raising=False)
    tries = []

    def source(live):
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError("no usable phone")
        return FakeSource(live)
    o, seen = serve_for(make_policy, {"usb_phone": source}, "usb_phone", 2)
    assert len(tries) == 3 and o.plays and seen


def test_capture_restarts_when_the_link_goes_silent(monkeypatch):
    from vision import phone_capture as pc
    monkeypatch.setattr(pc, "SILENT_S", 1, raising=False)  # longer than a process takes to start
    monkeypatch.setattr(pc, "W", 32)
    monkeypatch.setattr(pc, "H", 32)
    real, started = pc.subprocess.Popen, []

    def popen(cmd, **kw):  # one picture, then nothing, and the pipe stays open
        if cmd[0] == "adb":
            started.append(1)
            return real([sys.executable, "-c", "import time; time.sleep(30)"], **kw)
        return real([sys.executable, "-c", "import os, time; os.write(1, os.urandom(3072)); time.sleep(30)"], **kw)
    monkeypatch.setattr(pc.subprocess, "Popen", popen)
    cap, end, fresh = pc.PhoneCapture(), time.time() + 20, 0
    while fresh < 3 and time.time() < end:
        fresh += not cap.get(.1)[2]
    cap.close()
    assert fresh == 3 and len(started) >= 3


def test_league_checkpoint_loads_and_acts(tmp_path):
    from ml.league_model import ClashRoyaleNet

    net = ClashRoyaleNet(variant="final")
    ckpt = tmp_path / "league_final.pt"
    torch.save({"variant": "final", "state_dict": net.state_dict()}, ckpt)
    p = Policy(ckpt)
    action = p.act(frame())
    assert validate_action_message(action)["action_card_slot"] in range(5)
    assert len(action["heatmap_8x12"]) == 8 and len(action["heatmap_8x12"][0]) == 12


def test_capture_worker_survives_a_crash_and_get_fails_loudly_if_it_dies(monkeypatch, capsys):
    from vision import phone_capture as pc
    monkeypatch.setattr(pc, "RESTART_S", .05, raising=False)
    monkeypatch.setattr(pc, "W", 32)
    monkeypatch.setattr(pc, "H", 32)
    real, calls = pc.subprocess.Popen, []

    def popen(cmd, **kw):
        if cmd[0] == "adb":
            calls.append(1)
            if len(calls) == 1:
                raise FileNotFoundError("adb")  # first start crashes the worker
            return real([sys.executable, "-c", "import time; time.sleep(30)"], **kw)
        return real([sys.executable, "-c", "import os, time; os.write(1, os.urandom(3072)); time.sleep(30)"], **kw)
    monkeypatch.setattr(pc.subprocess, "Popen", popen)
    cap, end = pc.PhoneCapture(), time.time() + 20
    while cap.get(.1)[2] and time.time() < end:
        pass
    assert len(calls) >= 2 and cap.errors == 1 and "crashed, restarting" in capsys.readouterr().out
    cap.close()
    dead = pc.PhoneCapture.__new__(pc.PhoneCapture)  # a worker thread that is gone must not look like a quiet screen
    vars(dead).update(_thread=SimpleNamespace(is_alive=lambda: False), _stop=False, last_error="boom")
    with pytest.raises(RuntimeError, match="not running"):
        dead.get()


def test_failed_ffmpeg_start_does_not_leak_the_adb_process(monkeypatch):
    from vision import phone_capture as pc
    monkeypatch.setattr(pc, "RESTART_S", .02, raising=False)
    real, recs = pc.subprocess.Popen, []

    def popen(cmd, **kw):
        if cmd[0] == "adb":
            recs.append(real([sys.executable, "-c", "import time; time.sleep(30)"], **kw))
            return recs[-1]
        raise FileNotFoundError("ffmpeg")  # ffmpeg missing
    monkeypatch.setattr(pc.subprocess, "Popen", popen)
    cap, end = pc.PhoneCapture(), time.time() + 10
    while len(recs) < 3 and time.time() < end:
        time.sleep(.02)
    cap.close()
    time.sleep(.1)
    assert len(recs) >= 3
    assert all(r.poll() is not None for r in recs[:-1])  # every earlier adb process was killed, none orphaned


def test_get_raises_after_repeated_capture_errors(monkeypatch):
    from vision import phone_capture as pc
    monkeypatch.setattr(pc, "RESTART_S", .01, raising=False)

    def popen(cmd, **kw):
        raise FileNotFoundError(cmd[0])
    monkeypatch.setattr(pc.subprocess, "Popen", popen)
    cap, end = pc.PhoneCapture(), time.time() + 10
    while cap.bad_streak < pc.MAX_ERRORS and time.time() < end:
        time.sleep(.02)
    with pytest.raises(RuntimeError, match="in a row"):
        cap.get(.01)
    cap.close()


def test_timed_out_phone_read_is_never_overlapped_by_the_next_one():
    """A read FrameFallback gave up on is still running in its thread; the next tick must not start a second one."""
    import threading
    phone = orch.PhoneSource.__new__(orch.PhoneSource)
    gate, inside, peak, now = threading.Event(), [], [0], [0]

    def get(timeout):
        now[0] += 1
        peak[0] = max(peak[0], now[0])
        inside.append(1)
        gate.wait(5)  # a slow phone read
        now[0] -= 1
        return None, 0, True
    vars(phone).update(cap=SimpleNamespace(get=get), misses=0, in_match=True)
    first = threading.Thread(target=lambda: pytest.raises(TimeoutError, phone.read))
    first.start()
    while not inside:
        time.sleep(.01)
    with pytest.raises(TimeoutError, match="still running"):  # the next tick while the first read is stuck
        phone.read()
    assert len(inside) == 1 and peak[0] == 1
    gate.set()
    first.join(5)
    with pytest.raises(TimeoutError, match="no new phone frame"):  # lock released: reads work again
        phone.read()


REPO_ROOT = Path(__file__).resolve().parent.parent


def readme_export():
    """-> (code, path) of the README's blank-model export: python -c "...save('<path>')"."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"python -c \"([^\"]*?\.save\('([^']+)'\)[^\"]*)\"", readme)
    assert m, "README.md has no python -c \"...save('<path>')\" export command"
    return m.group(1), m.group(2)


def test_readme_export_is_where_the_watchdog_policy_server_looks(tmp_path, monkeypatch):
    """Follow the README: export the blank model, then start the policy server as the watchdog does."""
    from serve import watchdogs

    code, documented = readme_export()
    paths = {(REPO_ROOT / documented).resolve(), (REPO_ROOT / "stable_release/policy.pt").resolve()}
    for p in paths:
        if p.exists():
            pytest.skip(f"{p} already exists; not overwriting a real model")
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", 8766))
        except OSError:
            pytest.skip("port 8766 is in use; the policy server cannot bind it")
    monkeypatch.delenv("POLICY_MODEL", raising=False)  # the server must use its own default

    sup, log = None, tmp_path / "policy_server.log"
    try:
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr
        assert (REPO_ROOT / documented).exists(), f"export did not write {documented}"

        sup = watchdogs.Supervisor({"policy_server": watchdogs.DEFAULT_CHILDREN["policy_server"]}, log_dir=tmp_path)
        sup.start()
        up_at, end = None, time.monotonic() + 20  # torch import and model warm-up are slow on CI
        while time.monotonic() < end:
            sup.check_once()
            text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            child = sup.children["policy_server"]
            if "Traceback" in text or child.restarts or child.history:
                break
            if up_at is None and " -> ws://127.0.0.1:8766" in text:
                up_at, end = time.monotonic(), min(end, time.monotonic() + 1)  # stays up a moment longer
            time.sleep(watchdogs.POLL_INTERVAL_S)
        status = sup.status()["policy_server"]
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        assert "Traceback" not in text and "FileNotFoundError" not in text, text
        assert status["restarts"] == 0 and not sup.children["policy_server"].history, text
        assert status["alive"], text
        assert up_at is not None, f"policy server never reported it was serving:\n{text}"
    finally:
        procs = []
        if sup is not None:
            procs = [c.proc for c in sup.children.values() if c.proc is not None]
            sup.shutdown(grace_s=1.0)
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
        for p in paths:
            p.unlink(missing_ok=True)
