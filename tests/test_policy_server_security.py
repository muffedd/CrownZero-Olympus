"""serve/policy_server.py loads plain weights only and refuses browser pages from other origins."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import pytest
import torch

pytest.importorskip("websockets")
from websockets.asyncio.client import connect  # noqa: E402
from websockets.exceptions import InvalidStatus  # noqa: E402

from serve.policy_server import Policy, _load_model, run  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE = REPO_ROOT / "stable_release" / "v4-frozen" / "model.pt"


def test_shipped_checkpoint_loads_as_plain_weights():
    policy = Policy(RELEASE)
    assert sum(p.numel() for p in policy.model.parameters()) < 10_000_000


def test_full_pickle_checkpoint_is_refused(tmp_path):
    path = tmp_path / "pickled.pt"
    torch.save(torch.nn.Linear(2, 2), path)  # a whole module, which only a full pickle load can restore
    with pytest.raises(ValueError, match="weights_only=True"):
        _load_model(path)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_policy_server_checks_origin(monkeypatch):
    monkeypatch.delenv("DASHBOARD_ORIGINS", raising=False)
    port = _free_port()

    async def _run():
        policy = Policy(RELEASE)
        task = asyncio.create_task(run(policy, state_url="ws://127.0.0.1:9", port=port))
        url = f"ws://127.0.0.1:{port}"
        try:
            for _ in range(50):  # wait for the server to come up
                try:
                    async with connect(url):
                        break
                except OSError:
                    await asyncio.sleep(0.1)
            with pytest.raises(InvalidStatus) as exc:
                async with connect(url, origin="http://evil.example"):
                    pass
            assert exc.value.response.status_code == 403
            async with connect(url, origin="http://localhost:8080"):
                pass
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(_run())
