"""Origin allowlist for the local WebSocket servers.

The servers bind to 127.0.0.1, but any web page open in the user's browser can still try to
connect to a loopback port. Checking the ``Origin`` header stops that: browsers send it and
cannot fake it. Clients that are not browsers (the orchestrator, tests, scripts) send no
``Origin`` header and stay allowed.

Allowed browser origins are the dashboard's dev server (5173), preview server (4173) and the
offline dashboard (``python -m ui.dashboard``, port 8080) on 127.0.0.1 or localhost. For another
dashboard port, set ``DASHBOARD_ORIGINS`` to a comma-separated list of full origins.
"""

from __future__ import annotations

import os

DASHBOARD_PORTS = (4173, 5173, 8080)
WS_MAX_SIZE = 1_048_576  # 1 MiB cap per WebSocket frame to prevent memory exhaustion.


def allowed_origins() -> list[str | None]:
    origins: list[str | None] = [None]
    origins += [f"http://{h}:{p}" for h in ("127.0.0.1", "localhost") for p in DASHBOARD_PORTS]
    extra = os.environ.get("DASHBOARD_ORIGINS", "")
    origins += [o.strip().rstrip("/") for o in extra.split(",") if o.strip()]
    return origins
