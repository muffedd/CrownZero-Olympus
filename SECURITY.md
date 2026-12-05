# Security

CrownZero is a hackathon research project that runs on one laptop. This page says what it protects against, what it does not, and how to report a problem.

## Threat model

- **Local only.** Every server (policy server, orchestrator, mock publisher, dashboard) binds to `127.0.0.1`. Nothing listens on the network and nothing is sent to an outside service. No hosted AI API is called, at training or at inference time.
- **Browser pages cannot drive the control sockets.** A web page open in your browser can try to connect to a loopback port. The WebSocket servers check the `Origin` header against an allowlist (`serve/orchestrator.py`, `serve/ws_security.py`). Only the dashboard's own ports (4173, 5173, 8080) are accepted. Add another with `DASHBOARD_ORIGINS`. Non-browser clients send no `Origin` and are allowed, so this does not protect against another program already running as you.
- **The phone is dry-run by default.** The orchestrators print the taps they would make. Real taps need `--live` (`serve.orchestrator`) or `--live-adb` (`serve.league_orchestrator`), and only go through `vision/adb_executor.py`, which re-checks that the move is legal on a fresh screenshot. The agent plays Training Camp only.
- **No secrets.** The repository holds no keys or tokens, and the code reads none. `.env` and logs are in `.gitignore`.
- **Safe model loading.** Checkpoints load with `torch.load(..., weights_only=True)`, so a model file cannot run code when it is read. The league policy server has no fallback to full pickle loading. A `model.pt` that sits next to a `manifest.json` must match the SHA-256 recorded there, or it is refused.
- **Dependencies are pinned** in `requirements.txt`. Dependabot proposes updates. `pip-audit -r requirements.txt` checks them for known vulnerabilities.

## Not covered

- A hostile program already running on the same machine, or on the same user account.
- Untrusted phone screens or video: the state extractor parses frames with OpenCV and Pillow and has had no fuzzing.
- Running with `--trust-pickle` (`serve/policy_server.py`) on a checkpoint you did not make yourself. Do not.

## Reporting

Open a GitHub issue, or write to the maintainers listed in the README. Please do not post exploit details before we have had a chance to fix them.
