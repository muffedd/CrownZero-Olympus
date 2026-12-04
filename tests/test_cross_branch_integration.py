"""Cross-branch integration tests locking contracts across vision, sim, serve, and UI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from contracts.frame_validators import Validators
from serve.mock_publisher import MockStatePublisher
from sim.league_opponents import BridgeSpamBot, HeavyBeatdownBot, PassiveBot, RandomBot
from ui.dashboard.tools.mock_ws import frame_at
from vision.adb_executor import taps
from vision.state_extractor import message as vision_message


def test_navin_vision_message_passes_validators_with_unknown_next_card():
    spatial = np.zeros((14, 16, 12), dtype=np.float32)
    spatial[13, 8:, :] = 1.0
    glob = np.zeros(20, dtype=np.float32)
    glob[0] = 0.7
    glob[4:8] = [0, -1, -1, 4]
    glob[8:12] = [0.3, 0.0, 0.0, 0.4]
    glob[12] = -1.0  # occluded/non-deck next card emitted by live phone vision
    glob[13:19] = 1.0
    card_mask = np.array([1, 1, 0, 0, 1], dtype=np.uint8)
    tile_mask = np.zeros((8, 12), dtype=np.uint8)
    tile_mask[4:, :] = 1

    raw = vision_message(
        {"spatial": spatial, "glob": glob, "card_mask": card_mask, "tile_mask": tile_mask},
        ts=123456,
    )
    frame = Validators.validate_state_message(raw)
    assert frame.source == "usb_phone"
    assert frame.global_vector[12] == -1.0


def test_scripted_opponents_match_validators_and_adb_taps():
    frame = MockStatePublisher.state_frame(index=18, seed=3)
    obs = {"spatial_grid": frame.spatial_grid, "global_vector": frame.global_vector}
    for bot in (RandomBot(7), PassiveBot(), BridgeSpamBot(), HeavyBeatdownBot()):
        act = bot.act(obs)
        slot = act["action_card_slot"]
        r, c = act["action_zone_xy"]
        assert 0 <= slot <= 4
        assert 0 <= r < 8
        assert 0 <= c < 12
        # Verify compatibility with Navin's adb_executor.taps(slot, row, col, W, H)
        coords = taps(slot, r, c, 1080, 2408)
        assert (coords == []) if slot == 0 else (len(coords) == 2)


def test_ui_mock_ws_frame_passes_strict_validators():
    for t in (0.0, 1.5, 4.2, 9.8):
        msg = frame_at(t)
        validated = Validators.validate_action_message(msg)
        r, c = validated["action_zone_xy"]
        assert 0 <= r < 8 and 0 <= c < 12


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dashboard_feed_js_parses_both_wrapped_and_unwrapped_envelopes():
    wrapped = MockStatePublisher.message(index=5, seed=2)
    unwrapped = frame_at(2.5)
    node_script = (
        "import { parsePolicyMessage } from './ui/dashboard/src/parse.js';"
        "const [wRaw, uRaw] = JSON.parse(process.argv[1]);"
        "const w = parsePolicyMessage(wRaw);"
        "const u = parsePolicyMessage(uRaw);"
        "if (!w || !u) { console.error('parse failed', {w, u}); process.exit(1); }"
        "if (w.zone[0] < 0 || w.zone[0] >= 8 || w.zone[1] < 0 || w.zone[1] >= 12) process.exit(2);"
        "if (u.zone[0] < 0 || u.zone[0] >= 8 || u.zone[1] < 0 || u.zone[1] >= 12) process.exit(3);"
        "console.log(JSON.stringify({wZone: w.zone, uZone: u.zone}));"
    )
    payload = json.dumps([json.dumps(wrapped), json.dumps(unwrapped)])
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, payload],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["wZone"] == wrapped["policy_to_executor_and_ui"]["action_zone_xy"]
    assert out["uZone"] == unwrapped["action_zone_xy"]
