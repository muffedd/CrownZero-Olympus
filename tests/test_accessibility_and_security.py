"""Regression checks for dashboard accessibility and server security hardening."""

from __future__ import annotations

from pathlib import Path

from serve import policy_server
from ui.dashboard.__main__ import Handler

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_SRC = REPO_ROOT / "ui" / "dashboard" / "src"


def test_dashboard_accessibility_landmarks_and_aria() -> None:
    app_jsx = (UI_SRC / "App.jsx").read_text(encoding="utf-8")
    sidebar_jsx = (UI_SRC / "components" / "Sidebar.jsx").read_text(encoding="utf-8")
    toolbar_jsx = (UI_SRC / "components" / "Toolbar.jsx").read_text(encoding="utf-8")
    arena_jsx = (UI_SRC / "components" / "Arena.jsx").read_text(encoding="utf-8")
    hand_jsx = (UI_SRC / "components" / "Hand.jsx").read_text(encoding="utf-8")
    monitor_jsx = (UI_SRC / "components" / "Monitor.jsx").read_text(encoding="utf-8")
    chart_jsx = (UI_SRC / "components" / "Chart.jsx").read_text(encoding="utf-8")
    proof_jsx = (UI_SRC / "components" / "Proof.jsx").read_text(encoding="utf-8")
    app_css = (UI_SRC / "styles" / "app.css").read_text(encoding="utf-8")

    # Landmarks and skip navigation
    assert 'className="skip-link"' in app_jsx
    assert '<main id="main-content"' in app_jsx
    assert 'aria-label="Primary navigation"' in sidebar_jsx
    assert 'aria-current={tab === k ? \'page\' : undefined}' in sidebar_jsx
    assert 'aria-expanded={!collapsed}' in sidebar_jsx
    assert 'aria-valuenow={Math.round(w)}' in sidebar_jsx

    # Controls, live regions, meters, progressbars, keyboard chart support
    assert 'role="group" aria-label="Input source"' in toolbar_jsx
    assert 'role="status" aria-live="polite"' in toolbar_jsx
    assert 'role="img" aria-label={label}' in arena_jsx
    assert 'role="meter" aria-label="Current elixir"' in hand_jsx
    assert 'role="progressbar"' in monitor_jsx
    assert 'tabIndex={0}' in chart_jsx and 'onKeyDown={onKeyDown}' in chart_jsx
    assert 'aria-pressed={playing}' in proof_jsx
    assert 'aria-pressed="false"' not in proof_jsx

    # Focus-visible and reduced motion support
    assert ":focus-visible" in app_css
    assert "prefers-reduced-motion: reduce" in app_css
    assert ".skip-link" in app_css


def test_policy_server_origin_allowlist_and_safe_load() -> None:
    assert None in policy_server.ORIGINS
    assert "http://127.0.0.1:8080" in policy_server.ORIGINS
    assert "http://localhost:5173" in policy_server.ORIGINS
    src = (REPO_ROOT / "serve" / "policy_server.py").read_text(encoding="utf-8")
    assert "origins=ORIGINS" in src
    assert "weights_only=True" in src


def test_feed_restricts_ws_override_to_loopback() -> None:
    feed_js = (UI_SRC / "feed.js").read_text(encoding="utf-8")
    assert "isSafeWsUrl" in feed_js
    assert "ALLOWED_WS_HOSTS" in feed_js
    assert "127.0.0.1" in feed_js and "localhost" in feed_js


def test_dashboard_static_server_security_headers_and_path_traversal(tmp_path: Path) -> None:
    proof_dir = tmp_path / "proof"
    proof_dir.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    handler = Handler.__new__(Handler)
    handler.proof_dir = proof_dir
    handler.directory = str(tmp_path)

    escaped = handler.translate_path("/proof/../secret.txt")
    assert not Path(escaped).resolve().is_relative_to(proof_dir.resolve()) or escaped != str(secret.resolve())

    src = (REPO_ROOT / "ui" / "dashboard" / "__main__.py").read_text(encoding="utf-8")
    assert "X-Content-Type-Options" in src
    assert "X-Frame-Options" in src
    assert "Content-Security-Policy" in src
