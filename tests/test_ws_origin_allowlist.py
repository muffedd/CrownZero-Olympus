"""The league WebSocket servers refuse browser pages from other origins."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import InvalidStatus  # noqa: E402

from serve.league_orchestrator import LiveOrchestrator  # noqa: E402
from serve.league_policy_server import PolicyEngine  # noqa: E402
from serve.ws_security import allowed_origins  # noqa: E402


def test_allowlist_contents(monkeypatch):
    monkeypatch.delenv("DASHBOARD_ORIGINS", raising=False)
    origins = allowed_origins()
    assert None in origins
    assert "http://127.0.0.1:5173" in origins and "http://localhost:8080" in origins
    assert "http://evil.example" not in origins


def test_allowlist_env_extension(monkeypatch):
    monkeypatch.setenv("DASHBOARD_ORIGINS", "http://localhost:9000/, http://127.0.0.1:9001")
    origins = allowed_origins()
    assert "http://localhost:9000" in origins and "http://127.0.0.1:9001" in origins


def test_league_orchestrator_checks_origin(monkeypatch):
    monkeypatch.delenv("DASHBOARD_ORIGINS", raising=False)

    async def _run():
        ready, stop, bound = asyncio.Event(), asyncio.Event(), {}
        orch = LiveOrchestrator(
            engine=PolicyEngine(frame_stack=4, deterministic=True), source="mock", host="127.0.0.1", port=0, hz=15.0
        )

        def _on_ready(port: int) -> None:
            bound["port"] = port
            ready.set()

        task = asyncio.create_task(orch.run(stop_event=stop, on_ready=_on_ready))
        await asyncio.wait_for(ready.wait(), timeout=5.0)
        url = f"ws://127.0.0.1:{bound['port']}"
        try:
            with pytest.raises(InvalidStatus) as exc:
                async with connect(url, origin="http://evil.example"):
                    pass
            assert exc.value.response.status_code == 403
            async with connect(url, origin="http://localhost:5173") as ws:
                assert "policy_to_executor_and_ui" in json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            async with connect(url) as ws:  # no Origin header: not a browser
                await asyncio.wait_for(ws.recv(), timeout=5.0)
        finally:
            stop.set()
            await asyncio.wait_for(task, timeout=5.0)

    asyncio.run(_run())
