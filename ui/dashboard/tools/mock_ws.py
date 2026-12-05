#!/usr/bin/env python3
"""Send policy_to_executor_and_ui frames at 2 Hz for local UI checks.

Client payloads are discarded. A send that stalls closes that client only.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import math
import select
import socket
import struct
import sys
import threading
import time

SCHEMA_VERSION = json.loads((Path(__file__).resolve().parents[3] / "contracts" / "state_schema.json").read_text(encoding="utf-8"))["version"]

HOST = "127.0.0.1"
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
CARDS = [
    "knight",
    "archers",
    "giant",
    "musketeer",
    "valkyrie",
    "minions",
    "fireball",
    "arrows",
]


def handshake(conn):
    conn.settimeout(3)
    ok = False
    try:
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return False
            buf += chunk
            if len(buf) > 16384:
                return False
        key = None
        for line in buf.decode("iso-8859-1").split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                key = line.split(":", 1)[1].strip()
        if not key:
            return False
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode("ascii"), usedforsecurity=False).digest()).decode("ascii")
        conn.sendall(
            (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n"
                "\r\n"
            ).encode("ascii")
        )
        ok = True
    except OSError:
        ok = False
    finally:
        try:
            conn.settimeout(None)
        except OSError:
            ok = False
    return ok


def send_text(conn, text):
    payload = text.encode("utf-8")
    n = len(payload)
    if n < 126:
        header = bytes((0x81, n))
    elif n < 65536:
        header = bytes((0x81, 126)) + struct.pack("!H", n)
    else:
        header = bytes((0x81, 127)) + struct.pack("!Q", n)
    try:
        conn.settimeout(5)
        conn.sendall(header + payload)
    except OSError:
        return False
    finally:
        try:
            conn.settimeout(None)
        except OSError:
            return False
    return True


def still_open(conn):
    conn.setblocking(False)
    try:
        data = conn.recv(65535)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        try:
            conn.setblocking(True)
        except OSError:
            return False
    if not data:
        return False
    return (data[0] & 0x0F) != 0x8


def frame_at(t):
    cx = 5.5 + 4.2 * math.sin(t * 0.45)
    cy = 3.6 + 2.6 * math.sin(t * 0.28 + 0.6)
    heat = []
    best_v = -1.0
    best = (0, 0)
    for r in range(8):
        row = []
        for c in range(12):
            d2 = (c - cx) ** 2 * 0.7 + (r - cy) ** 2
            v = math.exp(-d2 / 5.0)
            row.append(round(v, 4))
            if v > best_v:
                best_v = v
                best = (r, c)
        heat.append(row)
    br, bc = best
    base = 0.55 + 0.12 * math.sin(t * 0.4)
    plays = []
    for i, (dr, dc) in enumerate(((0, 0), (0, 1), (1, 0))):
        plays.append(
            {
                "card": CARDS[(int(t) + i * 2) % len(CARDS)],
                "zone": [min(7, max(0, br + dr)), min(11, max(0, bc + dc))],
                "prob": round(max(0.05, base - i * 0.16), 4),
            }
        )
    win = min(0.98, max(0.02, 0.5 + 0.32 * math.sin(t * 0.2)))
    elixir = min(10.0, max(0.0, 5 + 4.5 * math.sin(t * 0.35 + 1.2)))
    slot = 0 if int(t * 2) % 9 == 0 else 1 + int(t) % 4
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_ms": int(time.time() * 1000),
        "action_card_slot": slot,
        "action_zone_xy": [br, bc],
        "heatmap_8x12": heat,
        "top3_plays": plays,
        "win_prob": round(win, 4),
        "est_enemy_elixir": round(elixir, 2),
        "inference_ms": round(3.5 + 2.8 * abs(math.sin(t * 0.9)), 2),
    }


def serve_client(conn):
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if not handshake(conn):
            return
        started = time.monotonic()
        next_t = started
        while True:
            wait = next_t - time.monotonic()
            if wait > 0:
                readable, _, _ = select.select([conn], [], [], wait)
                if readable and not still_open(conn):
                    return
                continue
            payload = json.dumps(frame_at(time.monotonic() - started), separators=(",", ":"))
            if not send_text(conn, payload):
                return
            next_t += 0.5
            now = time.monotonic()
            if next_t < now:
                next_t = now + 0.5
    finally:
        try:
            conn.close()
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="Send policy_to_executor_and_ui frames at 2 Hz.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind((HOST, args.port))
    except OSError as exc:
        print(f"cannot bind {HOST}:{args.port}: {exc}", file=sys.stderr)
        return 1
    srv.listen(16)
    print(f"ws://{HOST}:{args.port}", flush=True)
    while True:
        conn, _addr = srv.accept()
        threading.Thread(target=serve_client, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    sys.exit(main() or 0)
