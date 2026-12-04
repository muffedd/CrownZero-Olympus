import asyncio
import copy
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.frame_validators import ContractError, Validators as v  # noqa: E402
from serve.mock_publisher import MockStatePublisher as pub  # noqa: E402


def valid_grid():
    grid = np.zeros((14, 16, 12), dtype=np.float32)
    grid[13, 8:, :] = 1.0
    return grid


def valid_gvec():
    return pub.state_frame(0).global_vector.copy()


@pytest.fixture
def msg():
    return pub.state_message(3)


def test_shapes_come_from_schema():
    assert v.SPATIAL_SHAPE == (14, 16, 12)
    assert v.GLOBAL_SHAPE == (20,)
    assert v.CARD_MASK_SHAPE == (5,)
    assert v.TILE_MASK_SHAPE == (8, 12)
    assert v.DECISION_HZ == 2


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
    assert v.validate_legal_tile_mask(np.ones((8, 12))).dtype == np.uint8


def test_ragged_input_rejected():
    with pytest.raises(ContractError):
        v.validate_legal_card_mask([1, [0, 1], 1, 0, 1])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_spatial_grid_rejects_non_finite(bad):
    grid = valid_grid()
    grid[5, 3, 4] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_spatial_grid(grid)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("idx", [0, 7, 19])
def test_global_vector_rejects_non_finite(bad, idx):
    gvec = valid_gvec()
    gvec[idx] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_global_vector(gvec)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_masks_reject_non_finite(bad):
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_legal_card_mask(np.array([1, bad, 0, 0, 0]))
    tile = np.ones((8, 12))
    tile[0, 0] = bad
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_legal_tile_mask(tile)


def test_nan_in_b64_grid_rejected(msg):
    grid = valid_grid()
    grid[0, 0, 0] = np.nan
    msg["spatial_grid_b64"] = v.encode_array_b64(grid, "float32")
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_state_message(msg)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_in_json_global_vector_rejected(msg, bad):
    msg["global_vector"][0] = bad
    raw = json.dumps(msg)
    with pytest.raises(ContractError, match="non-finite"):
        v.validate_state_message(raw)


def test_spatial_grid_range_and_mask_channel():
    grid = valid_grid()
    grid[0, 0, 0] = 1.5
    with pytest.raises(ContractError, match=r"\[0.0, 1.0\]"):
        v.validate_spatial_grid(grid)
    grid = valid_grid()
    grid[13, 0, 0] = 0.5
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_spatial_grid(grid)


def test_non_numeric_dtypes_rejected():
    with pytest.raises(ContractError, match="dtype"):
        v.validate_legal_card_mask(np.array(["1", "1", "0", "0", "0"]))
    with pytest.raises(ContractError, match="dtype"):
        v.validate_legal_tile_mask(np.ones((8, 12), dtype=bool))


@pytest.mark.parametrize(
    "idx,val,match",
    [
        (0, 1.2, "elixir"),
        (0, 99, "elixir"),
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
    gvec = valid_gvec()
    gvec[idx] = val
    with pytest.raises(ContractError, match=match):
        v.validate_global_vector(gvec)


def test_unknown_next_card_id_allowed():
    gvec = valid_gvec()
    gvec[12] = -1.0
    v.validate_global_vector(gvec)


def test_global_vector_rejects_duplicate_hand_card():
    gvec = valid_gvec()
    gvec[5] = gvec[4]
    gvec[9] = gvec[8]
    with pytest.raises(ContractError, match="duplicate"):
        v.validate_global_vector(gvec)


def test_empty_hand_slot_allowed_with_zero_cost():
    gvec = valid_gvec()
    gvec[4], gvec[8] = -1, 0.0
    v.validate_global_vector(gvec)


def test_empty_slot_is_not_playable():
    gvec = valid_gvec()
    gvec[0] = 1.0
    gvec[4], gvec[8] = -1, 0.0
    v.validate_global_vector(gvec)
    assert v.expected_card_mask(gvec).tolist()[1] == 0


@pytest.mark.parametrize("bad", [2, -1, 0.5])
def test_card_mask_rejects_non_binary(bad):
    mask = [1, 0, 0, 0, 0]
    mask[1] = bad
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_legal_card_mask(mask)


def test_card_mask_requires_wait_legal():
    with pytest.raises(ContractError, match="wait_noop"):
        v.validate_legal_card_mask([0, 1, 1, 1, 1])


@pytest.mark.parametrize("bad", [0.5, 2, -1])
def test_tile_mask_binary(bad):
    tile = np.ones((8, 12))
    tile[3, 3] = bad
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_legal_tile_mask(tile)


def test_card_mask_follows_elixir_rule():
    gvec = valid_gvec()
    gvec[0] = 0.4
    gvec[4:8] = [0, 2, 3, 7]
    gvec[8:12] = [0.3, 0.5, 0.4, 0.3]
    assert v.expected_card_mask(gvec).tolist() == [1, 1, 0, 1, 1]
    v.check_card_mask_consistency(np.array([1, 1, 0, 1, 1], dtype=np.uint8), gvec)
    with pytest.raises(ContractError, match="inconsistent"):
        v.check_card_mask_consistency(np.array([1, 1, 1, 1, 1], dtype=np.uint8), gvec)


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


def test_state_message_rejects_card_mask_2_and_elixir_99(msg):
    bad_mask = copy.deepcopy(msg)
    bad_mask["legal_card_mask"] = [1, 2, 0, 0, 0]
    with pytest.raises(ContractError, match="0 or 1"):
        v.validate_state_message(bad_mask)
    bad_elixir = copy.deepcopy(msg)
    bad_elixir["global_vector"][0] = 99
    with pytest.raises(ContractError, match="elixir"):
        v.validate_state_message(bad_elixir)


def test_state_message_rejects_mask_illegal_for_elixir():
    message = pub.state_message(3)
    assert message["legal_card_mask"] == [1, 0, 0, 0, 0]
    message["legal_card_mask"] = [1, 1, 1, 1, 1]
    with pytest.raises(ContractError, match="inconsistent"):
        v.validate_state_message(message)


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
    good = {k: val for k, val in copy.deepcopy(v.SCHEMA["runtime_message_contract"]["policy_to_executor_and_ui"]).items() if not k.startswith("_")}
    good["heatmap_8x12"] = np.full((8, 12), 1 / 96).tolist()
    v.validate_action_message(good)
    for key, val in [
        ("action_card_slot", 5),
        ("action_card_slot", True),
        ("action_zone_xy", [8, 0]),
        ("heatmap_8x12", [[0.0]]),
        ("win_prob", float("nan")),
        ("win_prob", 1.5),
        ("est_enemy_elixir", 99),
        ("inference_ms", -1),
        ("top3_plays", [{"card": "hog_rider", "zone": [0, 0], "prob": 0.5}]),
        ("top3_plays", [{"card": "valkyrie", "zone": [8, 0], "prob": 0.5}]),
    ]:
        bad = copy.deepcopy(good)
        bad[key] = val
        with pytest.raises(ContractError):
            v.validate_action_message(bad)


def test_mock_frames_are_valid_and_deterministic():
    for i in range(400):
        state = pub.state_message(i, seed=1)
        v.validate_state_message(state)
        assert state == pub.state_message(i, seed=1)
        policy = pub.policy_message(i, seed=1)
        v.validate_action_message(policy)
        assert policy == pub.policy_message(i, seed=1)
        wrapped = pub.message(i, seed=1)
        assert wrapped["vision_to_policy"] == state
        assert wrapped["policy_to_executor_and_ui"] == policy
    assert pub.state_message(5, seed=1) != pub.state_message(5, seed=2)


def test_mock_timestamps_follow_2hz():
    ts = [pub.state_message(i)["timestamp_ms"] for i in range(5)]
    assert ts == [0, 500, 1000, 1500, 2000]


def test_publisher_defaults_to_local_2hz():
    publisher = pub()
    assert (publisher.host, publisher.port, publisher.hz) == ("127.0.0.1", 8765, 2)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_mock_publisher_websocket_2hz():
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    port = _free_port()

    async def scenario():
        server = asyncio.create_task(pub(port=port, hz=2, seed=0).run())
        ws = None
        try:
            for _ in range(50):
                try:
                    ws = await connect(f"ws://127.0.0.1:{port}", proxy=None)
                    break
                except OSError:
                    await asyncio.sleep(0.05)
            assert ws is not None, "mock publisher did not accept a connection"
            got = []
            t0 = time.monotonic()
            for _ in range(3):
                raw = json.loads(await asyncio.wait_for(ws.recv(), 2))
                state = v.validate_state_message(raw["vision_to_policy"])
                v.validate_action_message(raw["policy_to_executor_and_ui"])
                assert state.timestamp_ms == raw["policy_to_executor_and_ui"]["timestamp_ms"]
                got.append((time.monotonic(), state))
            gaps = [b[0] - a[0] for a, b in zip(got, got[1:])]
            assert all(0.35 < g < 0.65 for g in gaps), gaps
            idx = [frame.timestamp_ms // 500 for _, frame in got]
            assert idx == list(range(idx[0], idx[0] + 3))
            assert time.monotonic() - t0 < 2.0
        finally:
            server.cancel()
            if ws is not None:
                await ws.close()
            with pytest.raises(asyncio.CancelledError):
                await server

    asyncio.run(scenario())


def test_frame_fallback_timeout_and_invalid():
    from serve.league_watchdogs import FrameFallback

    fb = FrameFallback(timeout_s=0.150)
    good = pub.state_message(1)

    async def fast():
        return good

    async def slow():
        await asyncio.sleep(1.0)
        return pub.state_message(2)

    async def broken():
        raise ConnectionError("socket dropped")

    async def scenario():
        result = await fb.next_frame(slow)
        assert result.stale and result.frame is None and result.reason == "timeout"
        result = await fb.next_frame(fast)
        assert not result.stale and result.frame.timestamp_ms == 500
        t0 = time.monotonic()
        result = await fb.next_frame(slow)
        assert time.monotonic() - t0 < 0.3
        assert result.stale and result.reason == "timeout" and result.frame.timestamp_ms == 500
        result = fb.offer({**good, "legal_card_mask": [0, 0, 0, 0, 0]})
        assert result.stale and result.reason.startswith("invalid") and result.frame.timestamp_ms == 500
        result = await fb.next_frame(broken)
        assert result.stale and result.reason.startswith("source_error") and result.frame.timestamp_ms == 500
        result = fb.offer(pub.state_message(0))
        assert result.stale and "backwards" in result.reason

    asyncio.run(scenario())


def test_default_frame_timeout_is_150ms():
    from serve.league_watchdogs import FRAME_TIMEOUT_S, FrameFallback

    assert FRAME_TIMEOUT_S == 0.150
    assert FrameFallback().timeout_s == 0.150


def test_default_children_are_the_four_services():
    from serve.league_watchdogs import DEFAULT_CHILDREN

    assert set(DEFAULT_CHILDREN) == {"state_extractor", "policy_server", "adb_executor", "dashboard"}


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def test_supervisor_restarts_crashed_child_within_2s(tmp_path):
    from serve.league_watchdogs import Supervisor

    sup = Supervisor(
        {
            "crasher": [sys.executable, "-c", "import time; time.sleep(0.2); raise SystemExit(1)"],
            "steady": [sys.executable, "-c", "import time; time.sleep(30)"],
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


def test_start_is_idempotent(tmp_path):
    from serve.league_watchdogs import Supervisor

    child_py = tmp_path / "child.py"
    pidfile = tmp_path / "pids.txt"
    child_py.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).open('a').write(str(os.getpid()) + '\\n')\n"
        "time.sleep(60)\n"
    )
    sup = Supervisor(
        {"sleeper": [sys.executable, str(child_py), str(pidfile)]},
        log_dir=tmp_path / "logs",
    )
    pid = None
    try:
        sup.start()
        deadline = time.monotonic() + 3
        while not pidfile.exists() or not pidfile.read_text().strip():
            assert time.monotonic() < deadline, "child did not write its pid"
            time.sleep(0.02)
        pid = int(pidfile.read_text().splitlines()[0])
        assert sup.status()["sleeper"]["pid"] == pid
        sup.start()
        assert sup.status()["sleeper"]["pid"] == pid
        end = time.monotonic() + 0.8
        while time.monotonic() < end:
            if pidfile.read_text().splitlines() != [str(pid)]:
                break
            time.sleep(0.05)
        assert pidfile.read_text().splitlines() == [str(pid)]
        assert _pid_alive(pid)
    finally:
        sup.shutdown(grace_s=2)
        if pid is not None and _pid_alive(pid):
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    assert not _pid_alive(pid)


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGTERM/SIGINT handler delivery")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_stops_children(tmp_path, sig):
    repo = str(Path(__file__).resolve().parents[1])
    pidfile = tmp_path / "pids.json"
    logdir = tmp_path / "logs"
    outfile = tmp_path / "sup.out"
    script = tmp_path / "supervise.py"
    script.write_text(
        "import json, sys, threading, time\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from serve.league_watchdogs import Supervisor\n"
        "repo, pidfile, logdir = sys.argv[1:]\n"
        "sup = Supervisor(\n"
        "    {'sleeper': [sys.executable, '-c', 'import time; time.sleep(120)']},\n"
        "    log_dir=logdir,\n"
        ")\n"
        "def mark():\n"
        "    for _ in range(200):\n"
        "        st = sup.status()['sleeper']\n"
        "        if st['alive']:\n"
        "            Path(pidfile).write_text(json.dumps(sup.status()))\n"
        "            return\n"
        "        time.sleep(0.02)\n"
        "threading.Thread(target=mark, daemon=True).start()\n"
        "sup.run()\n"
    )
    with outfile.open("w") as logf:
        proc = subprocess.Popen(
            [sys.executable, str(script), repo, str(pidfile), str(logdir)],
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
    child_pid = None
    try:
        deadline = time.monotonic() + 5
        while not pidfile.exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise AssertionError(outfile.read_text() or "supervisor exited before it was ready")
            time.sleep(0.02)
        child_pid = json.loads(pidfile.read_text())["sleeper"]["pid"]
        assert _pid_alive(child_pid)
        os.kill(proc.pid, sig)
        rc = proc.wait(timeout=5)
        assert rc == 128 + sig
        deadline = time.monotonic() + 2
        while _pid_alive(child_pid):
            assert time.monotonic() < deadline, f"child {child_pid} still alive after signal {sig}"
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if child_pid is not None and _pid_alive(child_pid):
            os.kill(child_pid, getattr(signal, "SIGKILL", signal.SIGTERM))
