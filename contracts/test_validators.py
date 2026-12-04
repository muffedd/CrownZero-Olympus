import asyncio
import copy
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import validators as v  # noqa: E402
from contracts.validators import ContractError  # noqa: E402


def valid_grid():
    g = np.zeros((14, 16, 12), dtype=np.float32)
    g[13, 8:, :] = 1.0
    return g


def valid_gvec():
    return v.mock_state_frame(0).global_vector.copy()


def valid_tile_mask():
    t = np.zeros((8, 12), dtype=np.uint8)
    t[4:] = 1
    return t


@pytest.fixture
def msg():
    return v.mock_state_message(3)


# --- schema-derived constants -------------------------------------------------

def test_shapes_come_from_schema():
    assert v.SPATIAL_SHAPE == (14, 16, 12)
    assert v.GLOBAL_SHAPE == (20,)
    assert v.CARD_MASK_SHAPE == (5,)
    assert v.TILE_MASK_SHAPE == (8, 12)


# --- exact shapes -------------------------------------------------------------

@pytest.mark.parametrize("shape", [(14, 16, 11), (12, 16, 14), (16, 12, 14), (1, 14, 16, 12), (14 * 16 * 12,)])
def test_spatial_grid_rejects_wrong_shape(shape):
    with pytest.raises(ContractError, match="shape"):
        v.validate_spatial_grid(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("n", [0, 19, 21, 40])
def test_global_vector_rejects_wrong_shape(n):
    with pytest.raises(ContractError, match="shape"):
        v.validate_global_vector(np.zeros(n, dtype=np.float32))


def test_global_vector_rejects_2d():
    with pytest.raises(ContractError, match="shape"):
        v.validate_global_vector(valid_gvec()[None])


@pytest.mark.parametrize("mask", [[1, 1, 1, 1], [1, 1, 1, 1, 1, 1], [[1, 1, 1, 1, 1]]])
def test_card_mask_rejects_wrong_shape(mask):
    with pytest.raises(ContractError, match="shape"):
        v.validate_legal_card_mask(mask)


@pytest.mark.parametrize("shape", [(12, 8), (8, 11), (96,), (1, 8, 12)])
def test_tile_mask_rejects_wrong_shape(shape):
    with pytest.raises(ContractError, match="shape"):
        v.validate_legal_tile_mask(np.zeros(shape, dtype=np.uint8))


def test_valid_tensors_pass():
    assert v.validate_spatial_grid(valid_grid()).dtype == np.float32
    assert v.validate_global_vector(valid_gvec()).shape == (20,)
    assert v.validate_legal_card_mask([1, 0, 1, 0, 1]).tolist() == [1, 0, 1, 0, 1]
    assert v.validate_legal_tile_mask(valid_tile_mask().astype(float)).dtype == np.uint8


def test_ragged_input_rejected():
    with pytest.raises(ContractError):
        v.validate_legal_card_mask([1, [0, 1], 1, 0, 1])


# --- NaN / Inf ----------------------------------------------------------------

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_spatial_grid_rejects_non_finite(bad):
    g = valid_grid()
    g[5, 3, 4] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_spatial_grid(g)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("idx", [0, 7, 19])
def test_global_vector_rejects_non_finite(bad, idx):
    g = valid_gvec()
    g[idx] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_global_vector(g)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_masks_reject_non_finite(bad):
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_legal_card_mask(np.array([1, bad, 0, 0, 0]))
    t = valid_tile_mask().astype(float)
    t[0, 0] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_legal_tile_mask(t)


def test_nan_in_b64_grid_rejected(msg):
    g = valid_grid()
    g[0, 0, 0] = np.nan
    msg["spatial_grid_b64"] = v.encode_array_b64(g, "float32")
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_state_message(msg)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_in_json_global_vector_rejected(msg, bad):
    msg["global_vector"][0] = bad
    raw = json.dumps(msg)  # Python emits NaN/Infinity tokens; must still be rejected
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_state_message(raw)


# --- value / dtype checks -----------------------------------------------------

def test_spatial_grid_range_and_mask_channel():
    g = valid_grid()
    g[0, 0, 0] = 1.5
    with pytest.raises(ContractError, match=r"\[0.0, 1.0\]"):
        v.validate_spatial_grid(g)
    g = valid_grid()
    g[13, 0, 0] = 0.5
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_spatial_grid(g)


def test_non_numeric_dtypes_rejected():
    with pytest.raises(ContractError, match="dtype"):
        v.validate_legal_card_mask(np.array(["1", "1", "0", "0", "0"]))
    with pytest.raises(ContractError, match="dtype"):
        v.validate_legal_tile_mask(np.ones((8, 12), dtype=bool))


@pytest.mark.parametrize(
    "idx,val,match",
    [
        (0, 1.2, "elixir"),
        (2, 0.5, "flags"),
        (4, 8, "hand_card_ids"),
        (4, 1.5, "integers"),
        (8, 0.9, "cost_norm"),
        (12, -2, "next_card_id"),
        (12, 8, "next_card_id"),
        (15, -0.1, "tower_hp"),
    ],
)
def test_global_vector_field_rules(idx, val, match):
    g = valid_gvec()
    g[idx] = val
    with pytest.raises(ContractError, match=match):
        v.validate_global_vector(g)


def test_global_vector_rejects_duplicate_hand_card():
    g = valid_gvec()
    g[5] = g[4]
    g[9] = g[8]
    with pytest.raises(ContractError, match="duplicate"):
        v.validate_global_vector(g)


def test_empty_hand_slot_allowed_with_zero_cost():
    g = valid_gvec()
    g[4], g[8] = -1, 0.0
    v.validate_global_vector(g)


def test_card_mask_binary_and_wait_legal():
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_legal_card_mask([1, 2, 0, 0, 0])
    with pytest.raises(ContractError, match="wait_noop"):
        v.validate_legal_card_mask([0, 1, 1, 1, 1])


def test_tile_mask_binary():
    t = valid_tile_mask().astype(float)
    t[5, 3] = 0.5
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_legal_tile_mask(t)


def test_card_mask_follows_elixir_rule():
    g = valid_gvec()
    g[0] = 0.4  # 4 elixir
    g[4:8] = [0, 2, 3, 7]  # knight 3, giant 5, musketeer 4, arrows 3
    g[8:12] = [0.3, 0.5, 0.4, 0.3]
    assert v.expected_card_mask(g).tolist() == [1, 1, 0, 1, 1]
    v.check_card_mask_consistency(np.array([1, 1, 0, 1, 1], dtype=np.uint8), g)
    with pytest.raises(ContractError, match="inconsistent"):
        v.check_card_mask_consistency(np.array([1, 1, 1, 1, 1], dtype=np.uint8), g)


# --- schema 1.1.0 decisions --------------------------------------------------

def test_schema_decisions_recorded():
    assert v.SCHEMA_VERSION == "1.1.0"
    assert "spell" in v.SCHEMA["deck_config"]["universal_archetypes"]
    assert v.SPATIAL_SHAPE == (14, 16, 12)  # no spell channel: shape unchanged
    z = v.SCHEMA["action_spec"]["action_zone"]
    assert z["order"] == "[row, col]" and z["row_range"] == [0, 7] and z["col_range"] == [0, 11]
    assert list(v.TROOP_ROWS) == [4, 5, 6, 7] and v.FIRST_TROOP_GRID_ROW == 8
    assert v.SPELL_IDS == {6, 7}
    fields = v.SCHEMA["observation_spec"]["global_vector"]["fields"]
    assert [f for f in fields if "tower_hp" in f] == [
        "13: ally_left_tower_hp_norm", "14: ally_right_tower_hp_norm", "15: ally_king_tower_hp_norm",
        "16: enemy_left_tower_hp_norm", "17: enemy_right_tower_hp_norm", "18: enemy_king_tower_hp_norm",
    ]
    assert "/ 180" in fields[1] and "/ 10" in fields[0] and "/ 10" in fields[-1]


@pytest.mark.parametrize("row", [0, 3])
def test_tile_mask_rejects_troop_tiles_in_top_rows(row):
    t = valid_tile_mask()
    t[row, 6] = 1
    with pytest.raises(ContractError, match="troops only in rows 4..7"):
        v.validate_legal_tile_mask(t)


def test_tile_mask_bottom_rows_may_be_partial():
    t = valid_tile_mask()
    t[7, 5:7] = 0  # e.g. king tower cells
    v.validate_legal_tile_mask(t)


@pytest.mark.parametrize("grid_row", [0, 7])
def test_spatial_placement_channel_rejects_top_rows(grid_row):
    g = valid_grid()
    g[13, grid_row, 0] = 1.0
    with pytest.raises(ContractError, match="must be 0"):
        v.validate_spatial_grid(g)


def _frame(hand, elixir=10):
    g = valid_gvec()
    g[0] = elixir / 10
    g[4:8] = hand
    g[8:12] = [0.0 if c < 0 else v.CARD_COSTS[c] / 10 for c in hand]
    return v.StateFrame(0, "local_sim", valid_grid(), g, v.expected_card_mask(g), valid_tile_mask())


def test_action_wait_always_ok():
    v.validate_action_for_state(0, None, _frame([0, 1, 2, 3], elixir=0))


def test_action_troop_rows_and_spell_anywhere():
    f = _frame([0, 6, 1, 7])  # knight, fireball, archers, arrows
    v.validate_action_for_state(1, [4, 0], f)
    v.validate_action_for_state(3, (7, 11), f)
    for row in (0, 3):
        with pytest.raises(ContractError, match="troops only"):
            v.validate_action_for_state(1, [row, 5], f)
    for slot in (2, 4):  # spells: any of the 96 zones
        for zone in ([0, 0], [3, 11], [7, 6]):
            v.validate_action_for_state(slot, zone, f)


def test_action_rejects_masked_slot_and_bad_zone():
    f = _frame([2, -1, 0, 1], elixir=4)  # giant unaffordable, slot 1 empty
    with pytest.raises(ContractError, match="masked illegal"):
        v.validate_action_for_state(1, [5, 5], f)
    with pytest.raises(ContractError, match="masked illegal"):
        v.validate_action_for_state(2, [5, 5], f)
    with pytest.raises(ContractError, match="outside"):
        v.validate_action_for_state(3, [8, 0], f)
    with pytest.raises(ContractError, match="outside"):
        v.validate_action_for_state(3, [4, 12], f)
    with pytest.raises(ContractError):
        v.validate_action_for_state(5, [4, 0], f)
    with pytest.raises(ContractError):
        v.validate_action_for_state(True, [4, 0], f)
    t = valid_tile_mask()
    t[6, 2] = 0
    blocked = v.StateFrame(0, "local_sim", f.spatial_grid, f.global_vector, f.legal_card_mask, t)
    with pytest.raises(ContractError, match="not a legal troop tile"):
        v.validate_action_for_state(3, [6, 2], blocked)


def test_empty_slot_must_have_zero_cost_and_be_masked():
    g = _frame([0, -1, 1, 2]).global_vector.copy()
    assert v.expected_card_mask(g)[2] == 0
    g[9] = 0.3
    with pytest.raises(ContractError, match="cost_norm"):
        v.validate_global_vector(g)


def test_mock_elapsed_since_last_play_is_seconds_over_10():
    vals = [v.mock_state_frame(i).global_vector[19] for i in range(8)]
    assert np.allclose(vals, [0.0, 0.05, 0.1, 0.15] * 2)


def test_next_card_may_be_unknown():
    g = valid_gvec()
    g[12] = -1
    v.validate_global_vector(g)


def test_tile_mask_mapping_from_placement_channel():
    p = np.zeros((16, 12), dtype=np.float32)
    p[8:] = 1
    p[9, 3] = 0  # one cell of tactical row 4 blocked -> tile [4, 3] illegal
    p[14:, 5:7] = 0  # king tower cells -> tiles [7, 5], [7, 6] illegal
    t = v.tile_mask_from_placement(p)
    assert t.shape == (8, 12) and t.dtype == np.uint8
    assert not t[:4].any()
    assert t[4, 3] == 0 and t[7, 5] == 0 and t[7, 6] == 0
    assert t.sum() == 4 * 12 - 3


def test_state_message_rejects_inconsistent_tile_mask(msg):
    t = v.decode_array_b64(msg["legal_tile_mask_b64"], (8, 12), "uint8", "t").copy()
    t[6, 6] = 0
    msg["legal_tile_mask_b64"] = v.encode_array_b64(t, "uint8")
    with pytest.raises(ContractError, match="inconsistent with valid_troop_placement_mask"):
        v.validate_state_message(msg)


def test_schema_note_keys_are_not_message_fields():
    assert "_action_zone_xy" not in v.ACTION_MESSAGE_KEYS
    assert "action_zone_xy" in v.ACTION_MESSAGE_KEYS


# --- message contract ---------------------------------------------------------

def test_state_message_roundtrip(msg):
    frame = v.validate_state_message(msg)
    assert frame.spatial_grid.shape == (14, 16, 12) and frame.spatial_grid.dtype == np.float32
    assert frame.global_vector.shape == (20,)
    assert frame.legal_card_mask.shape == (5,)
    assert frame.legal_tile_mask.shape == (8, 12)
    assert v.validate_state_message(json.dumps(msg)).timestamp_ms == msg["timestamp_ms"]


@pytest.mark.parametrize("key", sorted(v.STATE_MESSAGE_KEYS))
def test_state_message_missing_key(msg, key):
    del msg[key]
    with pytest.raises(ContractError, match="missing"):
        v.validate_state_message(msg)


def test_state_message_extra_key(msg):
    msg["debug"] = 1
    with pytest.raises(ContractError, match="extra"):
        v.validate_state_message(msg)


@pytest.mark.parametrize(
    "key,val",
    [
        ("schema_version", "0.9.0"),
        ("source", "emulator"),
        ("timestamp_ms", -1),
        ("timestamp_ms", 1.5),
        ("timestamp_ms", True),
        ("spatial_grid_b64", "!!notbase64!!"),
        ("spatial_grid_b64", 123),
        ("legal_card_mask", [1, 1, 1, 1, 1, 1]),
    ],
)
def test_state_message_bad_fields(msg, key, val):
    msg[key] = val
    with pytest.raises(ContractError):
        v.validate_state_message(msg)


def test_state_message_truncated_tensors(msg):
    bad = copy.deepcopy(msg)
    bad["spatial_grid_b64"] = v.encode_array_b64(np.zeros((14, 16, 11)), "float32")
    with pytest.raises(ContractError, match="bytes"):
        v.validate_state_message(bad)
    bad = copy.deepcopy(msg)
    bad["legal_tile_mask_b64"] = v.encode_array_b64(np.ones((8, 11)), "uint8")
    with pytest.raises(ContractError, match="bytes"):
        v.validate_state_message(bad)


def test_invalid_json_rejected():
    with pytest.raises(ContractError, match="JSON"):
        v.validate_state_message("{not json")


def test_action_message_valid_and_invalid():
    example = v.SCHEMA["runtime_message_contract"]["policy_to_executor_and_ui"]
    good = {k: copy.deepcopy(x) for k, x in example.items() if not k.startswith("_")}
    good["heatmap_8x12"] = np.full((8, 12), 1 / 96).tolist()
    v.validate_action_message(good)
    for key, val in [
        ("action_card_slot", 5),
        ("action_zone_xy", [8, 0]),
        ("action_zone_xy", [0, 12]),
        ("heatmap_8x12", [[0.0]]),
        ("win_prob", float("nan")),
        ("est_enemy_elixir", 11.0),
        ("top3_plays", [{"card": "hog_rider", "zone": [0, 0], "prob": 0.5}]),
    ]:
        bad = copy.deepcopy(good)
        bad[key] = val
        with pytest.raises(ContractError):
            v.validate_action_message(bad)


# --- deterministic mock generator --------------------------------------------

def test_mock_frames_are_valid_and_deterministic():
    for i in range(400):
        m = v.mock_state_message(i, seed=1)
        v.validate_state_message(m)
        assert m == v.mock_state_message(i, seed=1)
    assert v.mock_state_message(5, seed=1) != v.mock_state_message(5, seed=2)


def test_mock_timestamps_follow_2hz():
    ts = [v.mock_state_message(i)["timestamp_ms"] for i in range(5)]
    assert ts == [0, 500, 1000, 1500, 2000]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_mock_publisher_websocket_2hz():
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    port = _free_port()

    async def scenario():
        server = asyncio.create_task(v.run_mock_publisher(port=port, hz=2, seed=0, max_frames=None))
        try:
            for _ in range(50):
                try:
                    ws = await connect(f"ws://127.0.0.1:{port}")
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            async with ws:
                got = []
                t0 = time.monotonic()
                for _ in range(3):
                    got.append((time.monotonic(), v.validate_state_message(await asyncio.wait_for(ws.recv(), 2))))
            gaps = [b[0] - a[0] for a, b in zip(got, got[1:])]
            assert all(0.35 < g < 0.65 for g in gaps), gaps
            idx = [f.timestamp_ms // 500 for _, f in got]
            assert idx == list(range(idx[0], idx[0] + 3))
            assert time.monotonic() - t0 < 2.0
        finally:
            server.cancel()
            with pytest.raises(asyncio.CancelledError):
                await server

    asyncio.run(scenario())


# --- 150 ms frame fallback (serve/watchdogs.py) ------------------------------

def test_frame_fallback_timeout_and_invalid():
    from serve.watchdogs import FrameFallback

    fb = FrameFallback(timeout_s=0.150)
    good = v.mock_state_message(1)

    async def fast():
        return good

    async def slow():
        await asyncio.sleep(1.0)
        return v.mock_state_message(2)

    async def broken():
        raise ConnectionError("socket dropped")

    async def scenario():
        r = await fb.next_frame(slow)
        assert r.stale and r.frame is None and r.reason == "timeout"
        r = await fb.next_frame(fast)
        assert not r.stale and r.frame.timestamp_ms == 500
        t0 = time.monotonic()
        r = await fb.next_frame(slow)
        assert time.monotonic() - t0 < 0.3
        assert r.stale and r.reason == "timeout" and r.frame.timestamp_ms == 500
        r = fb.offer({**good, "legal_card_mask": [0, 0, 0, 0, 0]})
        assert r.stale and r.reason.startswith("invalid") and r.frame.timestamp_ms == 500
        r = await fb.next_frame(broken)
        assert r.stale and r.reason.startswith("source_error") and r.frame.timestamp_ms == 500
        r = fb.offer(v.mock_state_message(0))
        assert r.stale and "backwards" in r.reason

    asyncio.run(scenario())


def test_supervisor_restarts_crashed_child_within_2s(tmp_path):
    from serve.watchdogs import Supervisor

    py = sys.executable
    sup = Supervisor(
        {
            "crasher": [py, "-c", "import time; time.sleep(0.2); raise SystemExit(1)"],
            "steady": [py, "-c", "import time; time.sleep(30)"],
        },
        log_dir=tmp_path,
    )
    sup.start()
    try:
        first_pid = sup.status()["crasher"]["pid"]
        steady_pid = sup.status()["steady"]["pid"]
        sup.children["crasher"].proc.wait(timeout=5)
        died = time.monotonic()
        while sup.status()["crasher"]["restarts"] == 0:
            sup.check_once()
            assert time.monotonic() - died < 2.0, "child not restarted within 2 s"
            time.sleep(0.05)
        st = sup.status()
        assert st["crasher"]["pid"] != first_pid
        assert st["steady"]["pid"] == steady_pid and st["steady"]["restarts"] == 0
    finally:
        sup.shutdown(grace_s=1.0)
    assert (tmp_path / "crasher.log").exists()


_STOP_SIGNALS = ["SIGTERM"] + (["SIGBREAK"] if hasattr(__import__("signal"), "SIGBREAK") else [])


@pytest.mark.parametrize("sig_name", _STOP_SIGNALS)
def test_main_shuts_down_children_on_stop_signal(tmp_path, monkeypatch, sig_name):
    import signal
    import threading

    from serve import watchdogs

    created = []

    class RecordingSupervisor(watchdogs.Supervisor):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            created.append(self)

    monkeypatch.setattr(watchdogs, "Supervisor", RecordingSupervisor)
    cfg = tmp_path / "children.json"
    cfg.write_text(json.dumps({"steady": [sys.executable, "-c", "import time; time.sleep(30)"]}))
    sig = getattr(signal, sig_name)
    before = signal.getsignal(sig)

    def fire():
        deadline = time.monotonic() + 5
        while not (created and created[0].status()["steady"]["alive"]):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        signal.raise_signal(sig)

    t = threading.Thread(target=fire)
    t.start()
    t0 = time.monotonic()
    watchdogs.main(["--config", str(cfg), "--only", "steady", "--log-dir", str(tmp_path / "logs")])
    t.join()
    assert time.monotonic() - t0 < 10
    proc = created[0].children["steady"].proc
    assert proc.poll() is not None, "child orphaned after stop signal"
    assert signal.getsignal(sig) is before


def test_supervisor_start_twice_does_not_duplicate_children(tmp_path, monkeypatch):
    from serve.watchdogs import Supervisor

    spawned = []  # every Popen the supervisor creates, so cleanup cannot miss one
    real_spawn = Supervisor._spawn

    def counting_spawn(self, child):
        real_spawn(self, child)
        if child.proc is not None:
            spawned.append(child.proc)

    monkeypatch.setattr(Supervisor, "_spawn", counting_spawn)
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    sup = Supervisor({"alpha": sleeper, "beta": sleeper}, log_dir=tmp_path)
    try:
        sup.start()
        first = {n: c.proc for n, c in sup.children.items()}
        assert len(spawned) == 2
        sup.start()
        assert len(spawned) == 2, "second start() spawned duplicate children"
        for n, c in sup.children.items():
            assert c.proc is first[n] and c.proc.poll() is None
    finally:
        sup.shutdown(grace_s=1.0)
        for p in spawned:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
    assert all(p.poll() is not None for p in spawned)



def test_watchdog_backoff_cap_leaves_room_within_restart_deadline():
    from serve import watchdogs

    # A restart is due at most MAX_BACKOFF_S after detection and is noticed at
    # most one poll later, so the 2 s deadline holds even at the backoff cap.
    assert watchdogs.MAX_BACKOFF_S + watchdogs.POLL_INTERVAL_S < watchdogs.RESTART_DEADLINE_S


def test_supervisor_crash_loop_backs_off_but_restarts_within_deadline(tmp_path, monkeypatch):
    from serve import watchdogs
    from serve.watchdogs import Supervisor

    spawned = []  # every Popen the supervisor creates, so cleanup cannot miss one
    real_spawn = Supervisor._spawn

    def tracking_spawn(self, child):
        real_spawn(self, child)
        if child.proc is not None:
            spawned.append(child.proc)

    monkeypatch.setattr(Supervisor, "_spawn", tracking_spawn)
    crasher = [sys.executable, "-c", "raise SystemExit(3)  # wd-test-crash-loop"]
    sup = Supervisor({"crasher": crasher}, log_dir=tmp_path)
    child = sup.children["crasher"]
    delays, latencies = [], []
    want_restarts = 6  # delays 0.1, 0.2, 0.4, 0.8, then capped at 1.5 twice
    try:
        sup.start()
        deadline = time.monotonic() + 15
        while child.restarts < want_restarts:
            assert time.monotonic() < deadline, f"only {child.restarts} restarts"
            seen = len(child.history)
            restarts = child.restarts
            sup.check_once()
            if len(child.history) > seen:  # exit detected on this poll
                delays.append(child.restart_due - child.history[-1][0])
            if child.restarts > restarts:
                latencies.append(time.monotonic() - child.history[-1][0])
            time.sleep(watchdogs.POLL_INTERVAL_S / 2)
        assert len(latencies) == want_restarts
        assert all(lat < watchdogs.RESTART_DEADLINE_S for lat in latencies), latencies
        # delays are (now + d) - now on the monotonic clock, so compare with a float tolerance
        assert all(d <= watchdogs.MAX_BACKOFF_S + 1e-6 for d in delays), delays
        assert max(delays) == pytest.approx(watchdogs.MAX_BACKOFF_S), "crash loop never reached the backoff cap"
        assert all(b >= a - 1e-6 for a, b in zip(delays, delays[1:])), "backoff must not shrink during a crash loop"
        assert len(child.history) >= want_restarts
        assert [code for _, code in child.history] == [3] * len(child.history)
    finally:
        sup.shutdown(grace_s=1.0)
        for p in spawned:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
    assert all(p.poll() is not None for p in spawned)


def test_supervisor_stable_run_resets_crash_backoff(tmp_path, monkeypatch):
    from serve import watchdogs
    from serve.watchdogs import Supervisor

    # STABLE_RUN_S is 10 s in production; shrink it so the test does not sleep 10 s.
    # check_once() reads the module global at call time, so the patch takes effect.
    monkeypatch.setattr(watchdogs, "STABLE_RUN_S", 0.5)
    spawned = []
    real_spawn = Supervisor._spawn

    def tracking_spawn(self, child):
        real_spawn(self, child)
        if child.proc is not None:
            spawned.append(child.proc)

    monkeypatch.setattr(Supervisor, "_spawn", tracking_spawn)
    crasher = [sys.executable, "-c", "raise SystemExit(4)  # wd-test-stable-reset"]
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)  # wd-test-stable-reset"]
    sup = Supervisor({"flaky": crasher}, log_dir=tmp_path)
    child = sup.children["flaky"]

    def poll_until(cond, timeout=5.0):
        end = time.monotonic() + timeout
        while not cond():
            assert time.monotonic() < end
            sup.check_once()
            time.sleep(0.02)

    try:
        sup.start()
        poll_until(lambda: len(child.history) == 1)
        assert child.consecutive_crashes == 1 and child.history[0][1] == 4
        child.argv = sleeper  # the restarted child stays up
        poll_until(lambda: child.restarts == 1)
        sup.check_once()
        assert child.consecutive_crashes == 1, "reset before the child ran STABLE_RUN_S"
        poll_until(lambda: child.consecutive_crashes == 0, timeout=watchdogs.STABLE_RUN_S + 2)
        assert time.monotonic() - child.started_at >= watchdogs.STABLE_RUN_S

        child.proc.kill()  # next crash must start the backoff from scratch
        child.proc.wait(timeout=5)
        poll_until(lambda: len(child.history) == 2)
        assert child.consecutive_crashes == 1
        assert child.restart_due - child.history[-1][0] == pytest.approx(0.1)
    finally:
        sup.shutdown(grace_s=1.0)
        for p in spawned:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
    assert all(p.poll() is not None for p in spawned)

@pytest.mark.parametrize("mock", [False, True])
def test_watchdog_supervises_serve_modules_not_vision_scripts(monkeypatch, tmp_path, mock):
    from serve import watchdogs

    seen = {}

    class CapturingSupervisor(watchdogs.Supervisor):
        def run(self):  # record the children instead of spawning them
            seen.update({n: c.argv for n, c in self.children.items()})

    monkeypatch.setattr(watchdogs, "Supervisor", CapturingSupervisor)
    watchdogs.main(["--log-dir", str(tmp_path)] + (["--mock-vision"] if mock else []))
    modules = {n: argv[argv.index("-m") + 1] for n, argv in seen.items()}
    expected = {"policy_server": "serve.policy_server"}
    expected.update({"mock_vision": "contracts.validators"} if mock else {"orchestrator": "serve.orchestrator"})
    assert modules == expected
    assert not any(m.startswith("vision.") for m in modules.values())
