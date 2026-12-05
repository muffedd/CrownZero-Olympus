"""scrcpy transport: wire format and gesture timing, with a fake socket and a fake clock (no phone, no network)."""
import socket
import struct
import subprocess

import pytest

from vision import scrcpy_transport as st
from vision.scrcpy_transport import ACTION_DOWN, ACTION_MOVE, ACTION_UP, ScrcpyControlClient, ScrcpySession, ScrcpyVideoReader


class FakeSock:
    def __init__(self, clock=None):
        self.sent, self.stamps, self.clock = [], [], clock

    def sendall(self, data):
        self.sent.append(bytes(data))
        if self.clock:
            self.stamps.append(self.clock())


class FakeClock:
    """Time only moves when the code under test sleeps (or reads the clock: 50 us per read, so spin loops terminate)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.00005
        return self.t

    def sleep(self, s):
        self.t += max(s, 0)


@pytest.fixture
def rig():
    clk = FakeClock()
    sock = FakeSock(clk)
    return ScrcpyControlClient(sock, (1080, 2400), clock=clk, sleep=clk.sleep), sock


def test_touch_packet_is_32_bytes_big_endian_exact():
    pkt = st.pack_touch(ACTION_DOWN, 540, 1200, 1080, 2400)
    assert len(pkt) == st.TOUCH_SIZE == 32 == struct.calcsize(">BBqiiHHHII")
    expected = (b"\x02" + b"\x00" + b"\xff\xff\xff\xff\xff\xff\xff\xfe"  # type, action, pointer id -2
                + b"\x00\x00\x02\x1c" + b"\x00\x00\x04\xb0"             # x=540, y=1200
                + b"\x04\x38" + b"\x09\x60"                             # screen 1080x2400
                + b"\xff\xff" + b"\x00\x00\x00\x00" + b"\x00\x00\x00\x00")  # pressure 1.0, action_button, buttons
    assert pkt == expected


def test_up_has_zero_pressure_and_fields_round_trip():
    up = st.unpack_touch(st.pack_touch(ACTION_UP, 10.6, 20.4, 720, 1600))
    assert up == dict(type=2, action=ACTION_UP, pointer_id=-2, x=11, y=20, screen_w=720, screen_h=1600, pressure=0, action_button=0, buttons=0)
    assert st.unpack_touch(st.pack_touch(ACTION_MOVE, 1, 2, 720, 1600))["pressure"] == 0xFFFF


def test_coordinates_are_big_endian_and_clamped_to_the_screen():
    pkt = st.pack_touch(ACTION_MOVE, 0x0102, 0x0304, 0x0FFF, 0x0FFF)
    assert pkt[10:14] == b"\x00\x00\x01\x02" and pkt[14:18] == b"\x00\x00\x03\x04"
    off = st.unpack_touch(st.pack_touch(ACTION_DOWN, -50, 99999, 720, 1600))
    assert (off["x"], off["y"]) == (0, 1599)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        st.pack_touch(7, 0, 0, 720, 1600)
    with pytest.raises(ValueError):
        st.pack_touch(ACTION_DOWN, 0, 0, 70000, 1600)


def test_drag_sequence_is_down_moves_up_in_about_38_ms(rig):
    client, sock = rig
    ms = client.fast_play_drag((100, 2000), (900, 800), moves=4)
    msgs = [st.unpack_touch(p) for p in sock.sent]
    assert [m["action"] for m in msgs] == [ACTION_DOWN, ACTION_MOVE, ACTION_MOVE, ACTION_MOVE, ACTION_MOVE, ACTION_UP]
    assert all(len(p) == 32 for p in sock.sent)
    assert (msgs[0]["x"], msgs[0]["y"]) == (100, 2000) and (msgs[-1]["x"], msgs[-1]["y"]) == (900, 800)
    xs = [m["x"] for m in msgs]
    assert xs == sorted(xs) and (msgs[-2]["x"], msgs[-2]["y"]) == (900, 800)  # monotonic glide, last MOVE already on target
    assert 37 <= ms <= 40
    assert sock.stamps[-1] - sock.stamps[0] == pytest.approx(0.038, abs=0.002)


def test_drag_events_are_evenly_spaced(rig):
    client, sock = rig
    client.fast_play_drag((0, 0), (500, 500), total_ms=38, moves=4)
    gaps = [b - a for a, b in zip(sock.stamps, sock.stamps[1:])]
    assert all(g == pytest.approx(0.0076, abs=0.0005) for g in gaps)


def test_two_tap_is_down_up_down_up_with_a_gap(rig):
    client, sock = rig
    ms = client.fast_two_tap((300, 2100), (600, 900))
    msgs = [st.unpack_touch(p) for p in sock.sent]
    assert [m["action"] for m in msgs] == [ACTION_DOWN, ACTION_UP, ACTION_DOWN, ACTION_UP]
    assert [(m["x"], m["y"]) for m in msgs] == [(300, 2100), (300, 2100), (600, 900), (600, 900)]
    assert sock.stamps[2] - sock.stamps[1] >= 0.012 - 1e-3
    assert 25 <= ms <= 40


def test_video_reader_asks_pyav_for_low_latency_and_fails_clearly_without_it(monkeypatch):
    assert ScrcpyVideoReader.AV_OPTIONS == {"fflags": "nobuffer", "flags": "low_delay"}
    monkeypatch.setattr(st, "have_av", lambda: False)
    with pytest.raises(RuntimeError, match="PyAV"):
        ScrcpyVideoReader(FakeSock()).start()


def test_server_command_uses_the_forward_tunnel_and_raw_h264():
    cmd = ScrcpySession.server_command("3.3.1", 0xABC)
    for opt in ("3.3.1", "scid=00000abc", "tunnel_forward=true", "video_codec=h264", "control=true", "audio=false", "send_frame_meta=false"):
        assert opt in cmd


def test_no_network_or_process_at_import_or_when_driving_a_client(monkeypatch, rig):
    def boom(*a, **k):
        raise AssertionError("network / process access")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    client, sock = rig
    client.fast_play_drag((1, 1), (2, 2))
    client.fast_two_tap((1, 1), (2, 2))
    assert len(sock.sent) == 10
