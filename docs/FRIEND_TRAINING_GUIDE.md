# Teammate training guide

This guide walks through training `ClashRoyaleNet` v2 from Clash Royale screen recordings (`.mp4`, `.mkv`, `.mov`) or live capture folders on a laptop or a cloud GPU machine, then running the live demo stack and the judge audit.

## Prerequisites

- Python 3.12
- `ffmpeg` on `PATH` for reading `.mp4`, `.mkv`, and `.mov` screen recordings
- `tmux` on Linux cloud GPU machines so overnight training keeps running if SSH disconnects
- `adb` and an Android phone with USB debugging enabled for live phone play
- Node.js if you want to run the Vite dev server for `ui/dashboard`

## Step 1: Pull the repository and install dependencies

Clone the repository or pull the latest branch. Use `feat/frontier-2026-rl` while the branch is open, or `main` after the merge.

```bash
git clone https://github.com/Hexraei/clash-royale-dl-model.git
cd clash-royale-dl-model
git checkout feat/frontier-2026-rl
git pull origin feat/frontier-2026-rl
```

Create a Python 3.12 virtual environment and install `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. If you use `uv`, run:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt --index-strategy unsafe-best-match
```

Verify that PyTorch sees your GPU before starting a long run:

```bash
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## Step 2: Add screen recordings or live capture folders

Place all Clash Royale screen recordings (`.mp4`, `.mkv`, or `.mov`) into `data/dataset_store/human_matches/`.

```bash
mkdir -p data/dataset_store/human_matches
cp /path/to/your/recordings/*.mp4 data/dataset_store/human_matches/
```

If you recorded matches directly from an Android phone with `vision/state_extractor.py live --batch`, copy those match folders into `data/dataset_store/human_matches/` as well. Each folder can sit next to the video files inside `data/dataset_store/human_matches/`.

## Step 3: Run a 2-minute sanity check

Run the fast check before launching an overnight GPU job. This verifies video decoding, state extraction, behavioral cloning warm-start, PPO rollouts, and checkpoint export without overwriting `stable_release/v4-frozen/`.

```bash
python scripts/train_from_recordings.py --fast --no-freeze
```

Wait for exit code `0`. Confirm that no missing dependency or video decoding error appears in the terminal output.

## Step 4: Run overnight GPU training inside tmux

Start a named `tmux` session on your GPU machine so the training process survives SSH disconnects.

```bash
tmux new -s clash-train
```

Inside the `tmux` session, activate your virtual environment and start the full 8-hour run using `ml/configs/frontier_full_8h.yaml`:

```bash
source .venv/bin/activate
python scripts/train_from_recordings.py \
    --recordings-dir data/dataset_store/human_matches \
    --config ml/configs/frontier_full_8h.yaml
```

To detach from `tmux` while training continues in the background, press `Ctrl+b` then `d`. To reattach later and check progress, run:

```bash
tmux attach -t clash-train
```

When the run finishes, it exports the frozen checkpoint, config, schema (`contracts/state_schema.json` v1.1.0), and SHA-256 manifest to `stable_release/v4-frozen/`.

## Step 5: Run the live demo stack and judge audit

### Start the live demo stack

Start the policy server with the trained checkpoint in Terminal 1:

```bash
python -m serve.policy_server --model stable_release/v4-frozen/model.pt
```

Start the 2 Hz orchestrator in Terminal 2. Open Clash Royale in Training Camp on the connected Android phone before passing `--live`:

```bash
python -m serve.orchestrator --source usb_phone --live
```

Use `--source usb_phone` without `--live` for a dry run that prints taps without sending them over ADB, or use `--source local_sim` to run against the local simulator without a phone.

Start the dashboard in Terminal 3:

```bash
python -m ui.dashboard
```

To run the policy server and orchestrator under automatic crash recovery (restarts a dead process within 2 seconds), start the watchdog supervisor instead of Terminals 1 and 2:

```bash
POLICY_MODEL=stable_release/v4-frozen/model.pt python -m serve.watchdogs
```

### Run the zero-flag judge audit

Run `audit/verify_submission.py` against the frozen checkpoint and audit logs:

```bash
python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt --logs audit/logs
```

The audit passes with exit code `0` when all gates succeed:

- Parameter count stays under the `10,000,000` cap (`ClashRoyaleNet` v2 has `1,742,593` parameters)
- Static AST scans find zero banned external AI APIs, pretrained weight loaders, or hardcoded gameplay rules in `ml/` and `serve/`
- CPU p95 inference latency stays under `15.0 ms` across 500 forward passes. Last recorded runs: `7.95 ms` (earlier model revision, machine not recorded) and `16.43 ms` (current model, machine not recorded, default threads, `audit/BENCHMARK_REPORT.md`). Re-measure on the demo laptop before quoting a number
- A 60-second blank-weight training run lowers loss strictly below its starting value
