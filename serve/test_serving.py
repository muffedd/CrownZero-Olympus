"""Tests for serve/league_policy_server.py and serve/league_orchestrator.py."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit.verify_submission import SubmissionVerifier
from contracts.frame_validators import ContractError, StateFrame, Validators
from serve.mock_publisher import MockStatePublisher
from serve.league_orchestrator import AdbActionDispatcher, LiveOrchestrator
from serve.league_policy_server import PolicyEngine, RollingFrameStack


class _ScriptedLogitModule(nn.Module):
    """Minimal torch module returning caller-chosen logits for masking tests."""

    def __init__(self, card_logits: list[float], zone_logits: np.ndarray) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.register_buffer("_card", torch.tensor(card_logits, dtype=torch.float32))
        self.register_buffer("_zone", torch.tensor(zone_logits, dtype=torch.float32).reshape(96))
        self.last_spatial_shape: tuple[int, ...] | None = None

    def forward(self, spatial: torch.Tensor, global_vector: torch.Tensor) -> dict[str, torch.Tensor]:
        self.last_spatial_shape = tuple(spatial.shape)
        bsz = spatial.shape[0]
        return {
            "card_logits": self._card.unsqueeze(0).expand(bsz, -1) + 0.0 * self.dummy,
            "zone_logits": self._zone.unsqueeze(0).expand(bsz, -1),
            "win_logit": torch.zeros((bsz, 1), dtype=torch.float32),
            "enemy_elixir": torch.full((bsz, 1), 5.5, dtype=torch.float32),
        }


def _find_card_id(*, is_spell: bool) -> int:
    for entry in Validators.DECK:
        if bool(entry["is_spell"]) is is_spell:
            return int(entry["id"])
    raise AssertionError("schema missing requested card type")


def test_rolling_frame_stack_four_and_one():
    stack4 = RollingFrameStack(frame_stack=4)
    assert stack4.output_shape == (56, 16, 12)

    f0 = MockStatePublisher.state_frame(index=0, seed=1).spatial_grid
    f1 = MockStatePublisher.state_frame(index=1, seed=1).spatial_grid
    f2 = MockStatePublisher.state_frame(index=2, seed=1).spatial_grid

    s0 = stack4.push(f0)
    assert s0.shape == (56, 16, 12)
    assert np.array_equal(s0[0:14], f0)
    assert np.array_equal(s0[42:56], f0)

    s1 = stack4.push(f1)
    assert np.array_equal(s1[0:14], f0)
    assert np.array_equal(s1[28:42], f0)
    assert np.array_equal(s1[42:56], f1)

    s2 = stack4.push(f2)
    assert np.array_equal(s2[28:42], f1)
    assert np.array_equal(s2[42:56], f2)

    stack4.reset()
    assert len(stack4) == 0

    stack1 = RollingFrameStack(frame_stack=1)
    assert stack1.output_shape == (14, 16, 12)
    assert stack1.push(f0).shape == (14, 16, 12)


def test_policy_engine_validation_and_checkpoint_roundtrip(tmp_path: Path):
    engine = PolicyEngine(frame_stack=4, deterministic=True)
    assert engine.parameter_count > 0

    msg = MockStatePublisher.state_message(index=6, seed=2)
    out = engine.infer(msg)
    Validators.validate_action_message(out)
    assert out["inference_ms"] >= 0.0
    assert 0.0 <= out["win_prob"] <= 1.0
    assert 0.0 <= out["est_enemy_elixir"] <= 10.0

    # Save blank state_dict and reload into a fresh PolicyEngine; outputs must match.
    ckpt_path = tmp_path / "blank_policy.pt"
    torch.save({"state_dict": engine.model.state_dict()}, ckpt_path)

    engine.reset()
    out_a = engine.infer(msg)
    reloaded = PolicyEngine(checkpoint=ckpt_path, frame_stack=4, deterministic=True)
    out_b = reloaded.infer(msg)
    assert out_a["action_card_slot"] == out_b["action_card_slot"]
    assert out_a["action_zone_xy"] == out_b["action_zone_xy"]
    assert np.allclose(out_a["heatmap_8x12"], out_b["heatmap_8x12"], atol=1e-6)

    # Corrupted incoming state message must fail contract validation.
    bad_msg = dict(msg)
    bad_msg["legal_card_mask"] = [0, 1, 1, 1, 1]  # wait slot illegal -> ContractError
    with pytest.raises(ContractError):
        engine.infer(bad_msg)


def test_policy_engine_masks_unaffordable_cards_and_troop_vs_spell_tiles():
    troop_id = _find_card_id(is_spell=False)
    spell_id = _find_card_id(is_spell=True)
    other_ids = [int(c["id"]) for c in Validators.DECK if int(c["id"]) not in {troop_id, spell_id}]
    hand = [troop_id, spell_id, other_ids[0], other_ids[1]]

    # Spatial grid with only rows 4..7 legal for troops.
    spatial = np.zeros(Validators.SPATIAL_SHAPE, dtype=np.float32)
    spatial[13, 8:, :] = 1.0
    tile_mask = np.zeros(Validators.TILE_MASK_SHAPE, dtype=np.uint8)
    tile_mask[4:, :] = 1

    # 1. Elixir = 0.0 -> all hand slots unaffordable; model strongly prefers slot 1, mask forces wait (0).
    gvec_zero = np.zeros(Validators.GLOBAL_SHAPE, dtype=np.float32)
    gvec_zero[0] = 0.0
    gvec_zero[4:8] = hand
    gvec_zero[8:12] = [Validators.CARD_COSTS[cid] / 10.0 for cid in hand]
    gvec_zero[12] = other_ids[2]
    gvec_zero[13:19] = 1.0

    zone_scores = np.zeros((8, 12), dtype=np.float32)
    zone_scores[1, 3] = 50.0  # enemy half (illegal for troops, legal for spells)
    zone_scores[6, 7] = 10.0  # ally half (legal for troops)

    mod = _ScriptedLogitModule([0.0, 40.0, 20.0, 0.0, 0.0], zone_scores)
    eng = PolicyEngine(model=mod, frame_stack=4, deterministic=True)
    frame_zero = StateFrame(
        timestamp_ms=500,
        source="local_sim",
        spatial_grid=spatial,
        global_vector=gvec_zero,
        legal_card_mask=Validators.expected_card_mask(gvec_zero),
        legal_tile_mask=tile_mask,
    )
    out_zero = eng.infer(Validators.encode_state_message(frame_zero))
    assert mod.last_spatial_shape == (1, 56, 16, 12)
    assert out_zero["action_card_slot"] == 0
    assert out_zero["action_zone_xy"] == [0, 0]

    # 2. Full elixir, troop preferred -> illegal enemy tile [1, 3] masked out, selects legal [6, 7].
    gvec_full = gvec_zero.copy()
    gvec_full[0] = 1.0
    frame_full = StateFrame(
        timestamp_ms=1000,
        source="local_sim",
        spatial_grid=spatial,
        global_vector=gvec_full,
        legal_card_mask=Validators.expected_card_mask(gvec_full),
        legal_tile_mask=tile_mask,
    )
    out_troop = eng.infer(Validators.encode_state_message(frame_full))
    assert out_troop["action_card_slot"] == 1
    assert out_troop["action_zone_xy"] == [6, 7]
    assert tile_mask[out_troop["action_zone_xy"][0], out_troop["action_zone_xy"][1]] == 1

    # 3. Full elixir, spell preferred (slot 2) -> can target enemy tile [1, 3].
    mod_spell = _ScriptedLogitModule([0.0, 5.0, 40.0, 0.0, 0.0], zone_scores)
    eng_spell = PolicyEngine(model=mod_spell, frame_stack=4, deterministic=True)
    out_spell = eng_spell.infer(Validators.encode_state_message(frame_full))
    assert out_spell["action_card_slot"] == 2
    assert out_spell["action_zone_xy"] == [1, 3]

    # 4. Non-spell with zero legal placement tiles falls back to wait (slot 0).
    empty_tiles = np.zeros(Validators.TILE_MASK_SHAPE, dtype=np.uint8)
    spatial_empty = spatial.copy()
    spatial_empty[13, :, :] = 0.0
    frame_blocked = StateFrame(
        timestamp_ms=1500,
        source="local_sim",
        spatial_grid=spatial_empty,
        global_vector=gvec_full,
        legal_card_mask=Validators.expected_card_mask(gvec_full),
        legal_tile_mask=empty_tiles,
    )
    out_blocked = eng.infer(Validators.encode_state_message(frame_blocked))
    assert out_blocked["action_card_slot"] == 0


def test_policy_server_self_test_cli():
    proc = subprocess.run(
        [sys.executable, "-m", "serve.league_policy_server", "--self-test", "--frames", "6"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["status"] == "ok"
    assert payload["frames"] == 6
    assert payload["parameters"] < 10_000_000
    assert payload["p95_inference_ms"] >= 0.0


def test_orchestrator_one_click_failover_and_dry_run():
    class _FakePhoneSource:
        name = "usb_phone"

        def __init__(self) -> None:
            self.index = 0
            self.closed = False

        async def next_state_message(self) -> dict[str, Any]:
            frame = MockStatePublisher.state_frame(index=self.index, seed=9)
            self.index += 1
            phone_frame = StateFrame(
                timestamp_ms=frame.timestamp_ms,
                source="usb_phone",
                spatial_grid=frame.spatial_grid,
                global_vector=frame.global_vector,
                legal_card_mask=frame.legal_card_mask,
                legal_tile_mask=frame.legal_tile_mask,
            )
            return Validators.encode_state_message(phone_frame)

        def on_action(self, action_msg: dict[str, Any]) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    async def _run():
        fake_phone = _FakePhoneSource()
        engine = PolicyEngine(frame_stack=4, deterministic=True)
        orch = LiveOrchestrator(
            engine=engine,
            source="mock",
            hz=20.0,
            live_adb=False,
            source_factories={"usb_phone": lambda: fake_phone},
        )
        try:
            env1 = await orch.step_once()
            assert env1 is not None
            assert env1["meta"]["source"] == "mock"
            Validators.validate_action_message(env1["policy_to_executor_and_ui"])

            # Switch to live local_sim (real ClashRoyaleEnv).
            ack_sim = await orch.switch_source("sim")
            assert ack_sim["ok"] is True
            assert ack_sim["source"] == "local_sim"
            env2 = await orch.step_once()
            assert env2 is not None
            assert env2["meta"]["source"] == "local_sim"
            assert env2["vision_to_policy"]["source"] == "local_sim"

            # Switch to usb_phone (injected fake phone source) in dry-run mode.
            ack_phone = await orch.switch_source("phone")
            assert ack_phone["ok"] is True
            assert ack_phone["source"] == "usb_phone"
            env3 = await orch.step_once()
            assert env3 is not None
            assert env3["meta"]["source"] == "usb_phone"
            assert env3["vision_to_policy"]["source"] == "usb_phone"
            assert orch.dispatcher.live_adb is False
            assert orch.dispatcher.dispatched_commands == []

            # Invalid source name keeps current source intact.
            ack_bad = await orch.switch_source("invalid_source_xyz")
            assert ack_bad["ok"] is False
            assert orch.active_source_name == "usb_phone"
        finally:
            await orch.close()
        assert fake_phone.closed is True

    asyncio.run(_run())


def test_orchestrator_frame_fallback_on_timeout():
    class _FlakySource:
        name = "mock"

        def __init__(self) -> None:
            self.calls = 0

        async def next_state_message(self) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                return MockStatePublisher.state_message(index=0, seed=3)
            await asyncio.sleep(0.25)  # Exceeds 50 ms timeout in this test
            return MockStatePublisher.state_message(index=self.calls, seed=3)

        def on_action(self, action_msg: dict[str, Any]) -> None:
            return None

        def close(self) -> None:
            return None

    async def _run():
        orch = LiveOrchestrator(
            engine=PolicyEngine(frame_stack=4, deterministic=True),
            source="mock",
            frame_timeout_s=0.05,
            source_factories={"mock": _FlakySource},
        )
        try:
            first = await orch.step_once()
            assert first is not None and first["meta"]["stale"] is False
            second = await orch.step_once()
            assert second is not None and second["meta"]["stale"] is True
            assert second["meta"]["fallback_reason"] == "timeout"
            assert orch.stale_frames == 1
        finally:
            await orch.close()

    asyncio.run(_run())


def test_orchestrator_ws_broadcast_control_and_slow_client_isolation():
    from websockets.asyncio.client import connect

    class _StalledClient:
        """Fake WebSocket client whose send() hangs indefinitely."""

        def __init__(self) -> None:
            self.closed = False

        async def send(self, payload: str) -> None:
            await asyncio.sleep(5.0)

        async def close(self) -> None:
            self.closed = True

    async def _run():
        port_ready = asyncio.Event()
        bound: dict[str, int] = {}
        stop_event = asyncio.Event()

        orch = LiveOrchestrator(
            engine=PolicyEngine(frame_stack=4, deterministic=True),
            source="mock",
            host="127.0.0.1",
            port=0,
            hz=15.0,
            send_timeout_s=0.08,
        )
        # Register a stalled dashboard client to verify it never blocks the loop.
        stalled = _StalledClient()
        orch.hub.register(stalled)

        def _on_ready(port: int) -> None:
            bound["port"] = port
            port_ready.set()

        server_task = asyncio.create_task(orch.run(stop_event=stop_event, on_ready=_on_ready))
        await asyncio.wait_for(port_ready.wait(), timeout=3.0)

        t0 = time.monotonic()
        received_frames: list[dict[str, Any]] = []
        async with connect(f"ws://127.0.0.1:{bound['port']}") as ws:
            # Receive first broadcast frame from mock source.
            raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
            frame = json.loads(raw)
            Validators.validate_action_message(frame["policy_to_executor_and_ui"])
            received_frames.append(frame)

            # Send 1-click source switch over WebSocket control channel.
            await ws.send(json.dumps({"type": "set_source", "source": "local_sim"}))
            ack = None
            for _ in range(10):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                if msg.get("type") == "control_ack":
                    ack = msg
                    break
            assert ack is not None and ack["ok"] is True and ack["source"] == "local_sim"

            # Wait for a frame emitted by local_sim.
            sim_frame = None
            for _ in range(10):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                if "policy_to_executor_and_ui" in msg and msg["meta"]["source"] == "local_sim":
                    sim_frame = msg
                    break
            assert sim_frame is not None
            Validators.validate_action_message(sim_frame["policy_to_executor_and_ui"])

        # Abrupt disconnect happened cleanly; verify loop stays fast (< 2s total) and stalled client was dropped.
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0
        await asyncio.sleep(0.15)
        assert stalled.closed is True

        stop_event.set()
        await asyncio.wait_for(server_task, timeout=3.0)
        assert orch.ticks >= 2

    asyncio.run(_run())


def test_adb_dispatcher_dry_run_safety():
    dispatcher = AdbActionDispatcher(live_adb=False, screen_dims=(1080, 2408))
    action = {
        "action_card_slot": 1,
        "action_zone_xy": [5, 4],
    }
    coords = dispatcher.compute_taps(action)
    assert len(coords) == 2
    cmds = asyncio.run(dispatcher.dispatch(action, active_source="usb_phone"))
    assert len(cmds) == 2
    assert dispatcher.dispatched_commands == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_orchestrator_envelope_parsed_by_dashboard_feed_js():
    async def _step():
        orch = LiveOrchestrator(engine=PolicyEngine(frame_stack=4, deterministic=True), source="local_sim")
        try:
            return await orch.step_once()
        finally:
            await orch.close()

    envelope = asyncio.run(_step())
    assert envelope is not None
    node_script = (
        "import { parsePolicyMessage } from './ui/dashboard/src/parse.js';"
        "const parsed = parsePolicyMessage(process.argv[1]);"
        "if (!parsed) { process.exit(1); }"
        "console.log(JSON.stringify({slot: parsed.slot, zone: parsed.zone, plays: parsed.plays.length}));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, json.dumps(envelope)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["slot"] == envelope["policy_to_executor_and_ui"]["action_card_slot"]
    assert out["zone"] == envelope["policy_to_executor_and_ui"]["action_zone_xy"]


def test_serve_directory_passes_submission_audit_scan():
    serve_root = REPO_ROOT / "serve"
    hits: list[str] = []
    for py_file in SubmissionVerifier._python_files(serve_root):
        hits.extend(SubmissionVerifier._scan_python(REPO_ROOT, py_file))
    for cfg_file in SubmissionVerifier._config_files(serve_root):
        hits.extend(SubmissionVerifier._scan_config(REPO_ROOT, cfg_file))
    assert hits == [], f"audit violations in serve/: {hits}"
