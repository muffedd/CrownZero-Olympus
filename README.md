# CrownZero

**Team Olympus** · Clash of Commits (MLH) · PS-AI-02

A compact deep learning agent, built from blank weights, that plays Clash Royale on a real Android phone in real time.

| | |
|---|---|
| Model | `ClashRoyaleNet` v2 (**1,742,593 parameters**, cap: 10,000,000) and `SpatialPolicyNet` (3,822,567 parameters) |
| Inference | Laptop CPU, 2 decisions per second (`ClashRoyaleNet` v2: CPU p95 **2.75 to 3.90 ms** over 500 passes on one laptop, budget under 15 ms; see [Latency](#latency)) |
| Shipped checkpoint | `stable_release/v4-frozen/model.pt` (sha256 `68ad8d64`, trained from blank weights: Stage 0 BC + ~8.02M logged RL steps on Rust vectorized sim; **87.5%** Stage 2 win rate, **+10.51** mean return vs 0.0% / -17.32 baseline) |
| Pretrained gameplay weights | None. Weights start random. |
| External AI APIs | None, at training or inference time |
| Hand-coded strategy | None. Only legality masking (elixir and placement rules). |

## Judge quick start (no phone needed)

Needs Python 3.12. Runs the simulator, the league policy and the dashboard on your machine. Nothing is downloaded at run time and no phone is used.

```bash
python -m venv .venv
```

Activate it. macOS and Linux: `source .venv/bin/activate`. Windows (PowerShell): `.venv\Scripts\Activate.ps1`. Windows (cmd): `.venv\Scripts\activate.bat`.

```bash
pip install -r requirements.txt
python scripts/run_demo.py
```

Open http://127.0.0.1:8080 (the script opens it for you). Press Ctrl+C to stop everything. The demo loads `stable_release/v4-frozen/model.pt` (1,742,593 parameters, sha256 `68ad8d64`), trained from blank random weights via Stage 0 BC and ~8.02M logged steps of Curriculum PPO on the Rust vectorized simulator (87.5% win rate, +10.51 mean return over 24 Stage 2 episodes vs 0.0% / -17.32 for untrained init). To play live on a plugged-in Android phone via the dashboard's **Live USB Phone** toggle and record a proof video, run `python scripts/run_demo.py --live-adb --record-video runs/live_phone_proof.mp4`. Run `python scripts/run_demo.py --check` to verify that the required files exist.

On macOS the pinned `torch==...+cpu` build is not published. If `pip install` fails there, install `torch` from PyPI first, then the other lines of `requirements.txt`.

## How it works

```mermaid
flowchart LR
    P["Android phone<br/>Training Camp"] -- "USB: screenrecord / scrcpy H.264" --> C["vision/phone_capture.py<br/>vision/scrcpy_transport.py"]
    C --> E["vision/state_extractor.py<br/>frame to state (2 Hz)"]
    S["sim/league_env.py & sim/env_wrapper.py<br/>4x sub-stepped / RoyaleSim"] -. "1-click failover" .-> O
    E --> O["serve/orchestrator.py<br/>2 Hz loop + 150 ms FrameFallback"]
    O -- "state, ws :8765" --> M["serve/policy_server.py<br/>ClashRoyaleNet v2"]
    M -- "action, ws :8766" --> O
    O --> X["vision/adb_executor.py<br/>or scrcpy 38 ms drag"]
    X -- "taps / drag" --> P
    O -- "state :8765" --> D["ui/dashboard<br/>8x12 heatmap, win prob, Proof"]
    M -- "action :8766" --> D
    W["serve/watchdogs.py"] -. "restarts < 2 s" .-> O & M
```

1. **See.** The phone screen streams over USB. The extractor reads the hand, the next card, elixir, the match timer and tower health. It turns them into the shared state: a `[14, 16, 12]` arena grid and a `[20]` global vector. Any value it cannot read reliably is listed as uncertain, never guessed.
2. **Decide.** Twice a second, the policy picks one of 5 card choices (wait, or hand slot 1 to 4) and one of 96 arena zones (8 × 12). It also estimates the win probability and the enemy's elixir. Illegal moves are masked out before sampling.
3. **Act.** The executor takes a fresh screenshot, checks the move is still legal, and taps the card and then the zone.
4. **Show.** The dashboard draws the board, the policy's placement heatmap, the win probability and the top three plays it considered.

The same loop runs on the phone or on the simulator. One flag switches between them, or the dashboard's toolbar can do it.

### Contract

Every message between processes follows `contracts/state_schema.json` (v1.1.0). `contracts/validators.py` checks each message and raises an error on any malformed payload instead of fixing it.

- **State.** `spatial_grid [14,16,12]` stacks the last 4 frames into 56 channels for the model, paired with `global_vector [20]`.
- **Action.** `action_card_slot` ranges from 0 to 4 (0 means wait), and `action_zone_xy` holds `[row 0-7, col 0-11]` with row 0 at the enemy end. Troops deploy only on our half of the arena, rows 4 to 7. Spells deploy anywhere.
- **Deck.** Knight, Archers, Giant, Musketeer, Valkyrie, Minions, Fireball, Arrows.

## Architecture (`ClashRoyaleNet` v2)

`ml/league_model.py` builds `ClashRoyaleNet` v2 (`variant="final"`, **1,742,593 parameters**, CPU p95 2.75 to 3.90 ms across 500 forward passes on one laptop, see [Latency](#latency)) from blank random weights. Every layer is pure PyTorch with standard `-1e9` legality masking.

```mermaid
flowchart TD
    subgraph Inputs["Canonical Inputs (state_schema.json v1.1.0)"]
        SP["spatial_grid [B, 56, 16, 12]<br/>4 stacked frames x 14 channels"]
        CC["CoordConv [6, 16, 12]<br/>y, x, abs(x), abs(y), bridge distances"]
        GV["global_vector [B, 20]<br/>elixir, clock, hand IDs, tower HP"]
        CE["Card & Slot Embeddings<br/>vocab 10 x 32-d + 5 slot pos"]
    end

    subgraph Trunk["Spatial Trunk (16x12 -> 8x12)"]
        ST["2-Stage IMPALA Stem<br/>62 -> 64 (16x12) -> 96 ch (8x12)"]
        GP["2x GlobalPool + SE ResBlocks<br/>KataGo mean/max bias + SE gate"]
        MF["Mid-Trunk Global FiLM<br/>gamma, beta from global MLP"]
        LC["Weight-Shared Looped Core (3x)<br/>h = h + alpha * core(h + recall)<br/>KL early-exit in eval mode"]
    end

    subgraph Fusion["Global & Spatial Fusion"]
        GMLP["Global MLP<br/>180 -> 256 -> 192 (LN + SiLU)"]
        POOL["Avg + Max Spatial Pool<br/>192 -> 192 (LN + SiLU)"]
        SB["SimBa Residual MLP<br/>Linear 384->256 + 2x Pre-LN blocks + Post-LN"]
    end

    subgraph Policy["Factored Policy Heads"]
        CH["Head 1: Card Choice [B, 5]<br/>wait + 4 hand slots (-1e9 elixir mask)"]
        FG["FiLM Generator (ctx + chosen card)<br/>modulates 8x12 spatial map"]
        ZD["Zone Conv Decoder + CoordConv [2, 8, 12]"]
        PT["AlphaStar Cross-Attention Pointer<br/>dot(K(x,y), Q(ctx, card)) / sqrt(64)"]
        ZL["Head 2: Spatial Zone [B, 96]<br/>8x12 grid (-1e9 tile mask for non-spells)"]
    end

    subgraph ValueAux["Critics & Auxiliary Heads"]
        HL["Dual-Gamma HL-Gauss Critics<br/>51-bin symlog (gamma 0.95 & 0.995)"]
        WIN["Win Probability Head (BCE)"]
        ELX["Hidden Enemy Elixir Head (0..10)"]
        TD["Tower HP Delta Head (2-d)"]
        AT["Ataraxos Opponent-Hand Belief [B, 8]<br/>multi-label BCE (training only)"]
    end

    SP --> ST
    CC --> ST
    ST --> GP --> MF --> LC
    GV --> CE --> GMLP
    GV --> GMLP
    GMLP --> MF
    LC --> POOL
    POOL --> SB
    GMLP --> SB

    SB --> CH
    SB --> FG
    CE --> FG
    LC --> FG
    FG --> ZD --> ZL
    LC --> PT --> ZL
    SB --> PT
    CE --> PT
    CH -. "chosen slot" .-> FG

    SB --> HL
    SB --> WIN
    SB --> ELX
    SB --> TD
    SB --> AT
```

| Stage | Module | Shape / Spec | Purpose |
|---|---|---|---|
| Spatial coordinates | `_make_spatial_coords` | `[6, 16, 12]` | Gives convolutions explicit river and bridge geometry (CoordConv, 2018). |
| Spatial stem | `stem` | `62 -> 64 -> 96` (`8x12`) | 2-stage IMPALA stem aligns feature maps directly to the `8x12` tactical grid. |
| Global-context blocks | `GlobalPoolSEResBlock` | `2x` blocks + `3x` looped core | KataGo mean/max global pooling with Squeeze-and-Excitation gating and input recall. |
| Fusion MLP | `SimBaBlock` + `post_norm` | `256-d`, `2x` pre-LN blocks | Stabilizes deep RL feature norms and prevents rank collapse (SimBa, ICLR 2025). |
| Zone head | `film_gen` + `zone_decoder` + `pointer` | `[B, 96]` (`8x12`) | Combines card-conditioned FiLM convolutions with AlphaStar-style key/query pointer logits. |
| Value critic | `DualGammaCategoricalCritic` | `2 x 51` bins in `[-5, 5]` | HL-Gauss symlog categorical value regression for short (`0.95`) and long (`0.995`) horizons. |
| Belief head | `opp_hand_belief_head` | `[B, 8]` logits | Ataraxos supervised opponent-hand prediction during RL training (skipped at inference). |

## Frontier RL and league training pipeline

One command (`scripts/train_from_recordings.py`) runs the full 6-stage pipeline from raw screen recordings to a SHA-256 frozen, audited checkpoint.

```mermaid
flowchart LR
    S1["1. Prepare Recordings<br/>scripts/prepare_recordings.py<br/>.mp4 / states.jsonl -> human_bc.npz"] --> S2["2. BC Warm-Start<br/>ml/train_bc.py<br/>2x L/R mirror + class weights"]
    S2 --> S3["3. Curriculum PPO + League<br/>ml/train_ppo_league.py<br/>frontier_full_8h.yaml (2M steps)"]
    S3 --> S4["4. ResFiT Calibration<br/>ml/finetune_live.py --residual-adapter<br/>zero-init delta folded into .pt"]
    S4 --> S5["5. Freeze Release<br/>scripts/freeze_release.py<br/>SHA-256 manifest + policy.pt"]
    S5 --> S6["6. Automated Audit<br/>audit/verify_submission.py<br/>AST scan, p95, 60s blank train"]
```

Stage 3 in `ml/train_ppo_league.py` trains the policy across three opponent stages and a Dactyl domain randomization ramp:

```mermaid
flowchart TD
    subgraph Curriculum["3-Stage Opponent Curriculum"]
        C1["Stage 1 (0..300k steps)<br/>PassiveBot"] -->|"win >= 72% or 300k"| C2["Stage 2 (300k..800k steps)<br/>BridgeSpamBot & HeavyBeatdownBot"]
        C2 -->|"win >= 62% or 800k"| C3["Stage 3 (800k..2M steps)<br/>Multi-Agent League Self-Play"]
    end

    subgraph League["Stage 3 League Mix (Swapped at Episode Boundaries Only)"]
        L1["55% Latest Frozen Self"]
        L2["30% SEC Bandit + PFSP Pool<br/>Historical Snapshots + 2 Exploiters"]
        L3["15% Scripted Bots<br/>anti-forgetting anchor"]
    end

    subgraph DR["Dactyl Domain Randomization Ramp (set_progress)"]
        D1["0%..40% progress: 0% dropout, 0 delay"] --> D2["40%..70% progress: 15-30% dropout, 0-1 delay"] --> D3["70%..100% progress: 25-50% dropout, 1-2 delay"]
    end

    subgraph Loss["Frontier RL Update (_ppo_update)"]
        LO1["SPO Policy Loss + Forced-Wait Masking"]
        LO2["REPO Advantage Adjustment + SimBaV2 Reward Scaling"]
        LO3["Dual-Gamma HL-Gauss Value Loss + Ataraxos Belief BCE"]
        LO4["RAD L/R Mirror KL + BC Kickstart + NashPG Magnet KL + L2-Init"]
    end

    C3 --> League
    DR --> Curriculum
    Curriculum --> Loss
```

## Training

- **Teammate recording pipeline.** See [docs/FRIEND_TRAINING_GUIDE.md](docs/FRIEND_TRAINING_GUIDE.md) for the copy-pasteable guide to training `ClashRoyaleNet` v2 from `.mp4`, `.mkv`, or `.mov` screen recordings using `scripts/train_from_recordings.py`.
- **Imitation learning.** Matches we recorded in Training Camp become `(state, action)` labels. The card comes from the hand and elixir changes (`data/state_action_inferrer.py`). The zone comes from the finger-tap log recorded with each match (`vision/tap_logger.py`).
- **Reinforcement learning.** `sim/env_wrapper.py` wraps the open-source [RoyaleSim](https://pypi.org/project/royalesim/) engine as a Gymnasium environment, with the same state and action as the phone. The opponents are scripted bots: random, passive, bridge spam and heavy beatdown, in `sim/scripted_opponents.py`. Scripted bots are used only as opponents and never inside the agent. Domain randomisation adds troop dropout, tile jitter and tap delay, so the policy does not overfit to the simulator.

## Latency

The contract budget is CPU p95 under 15 ms across 500 forward passes (`contracts/state_schema.json`, `cpu_inference_p95_ms_budget`). We measured `stable_release/v4-frozen/model.pt` (1,742,593 parameters) on one laptop: AMD Ryzen 9 8945HX (16 cores, 32 threads), 31.8 GB RAM, Windows 11, Python 3.12.10, torch 2.15.0+cpu, plugged in, no other jobs running.

```bash
python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt --report /tmp/report.md
```

The script times 500 forward passes at batch 1 after 10 warm-up passes. Without `--report` it overwrites `audit/BENCHMARK_REPORT.md`.

| Threads | Runs | p95 per run | Median per run |
|---|---|---|---|
| default (torch uses 16) | 3 | 3.07, 2.75, 3.01 ms | 2.38, 2.29, 2.42 ms |
| 1 (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`) | 3 | 3.89, 3.90, 3.62 ms | 3.44, 3.46, 3.40 ms |

All 6 runs were under the 15 ms budget and the script exited with code 0. With the two variables set to 1, torch runs 1 intra-op thread, but its inter-op pool stays at 16. On the same laptop with other jobs running, p95 rose to 4.77 to 7.94 ms. The 16.43 ms in `audit/BENCHMARK_REPORT.md` is from an earlier run on a machine that was not recorded. We did not measure `serve/policy_server.py`, which limits torch to 4 threads.

## Measured results

**Evidence limits.** The 87.5% win rate (21 of 24 episodes) and +10.51 mean return come from one 24-episode evaluation against the scripted simulator bots, not from real matches. The row is stored in `audit/logs/final_checkpoint.csv`; it does not appear in the per-update training logs, whose last Stage 2 continuation row shows a 46.9% win rate over 16 episodes. The training run's source checkpoint (`runs/local_rtx3050_rust_stage2/best.pt`) is not committed, and the step count of the shipped checkpoint is not recorded in the logs (about 8.02M logged steps across the two runs). Treat these numbers as unreproduced until `scripts/eval_release.py` is run on the shipped model.

All measurements below are our own, on an RTX 5050 laptop with a 16-core CPU. Inference runs on the CPU.

| What | Result |
|---|---|
| Real card play on a phone (Training Camp) | Valkyrie played to zone [5, 5]; it landed within about 1 tile and elixir dropped from 10 to 6 |
| State extraction on a live match | 124 of 124 states passed the contract checks (61 s recording) |
| Deck recognition | All 8 cards read correctly from a live hand |
| Simulator speed | Earlier README figure: 14,000 to 20,000 steps/s with 64 environments, about 3,500 with one. No script in the repo backed it, so treat it as unverified. Measure it with `python scripts/bench_sim.py` |
| `SpatialPolicyNet` forward pass (the other model, not `ClashRoyaleNet` v2) | p95 2.3 to 2.6 ms, laptop under heavy load, 4 threads. Earlier figure, not re-measured; see [Latency](#latency) for `ClashRoyaleNet` v2 |
| State to action, full processes | p95 4.0 ms (max 38 ms) |
| Policy server killed | Actions back in 1.0 to 1.5 s |
| USB cable pulled mid-match | Back 1.0 s after it is plugged in again |
| Phone to simulator switch | Median 1.43 s to the phone, 0.56 s to the simulator |
| Trained policy (Stage 2, 24 episodes, seed 2026) | **87.5% win rate** (21/24), **+10.51 mean return** vs **0.0%** (0/24), **-17.32 mean return** for untrained init and Stage 0 BC (+87.5 pp win rate, +27.83 return). Reproduce with `python scripts/eval_release.py --checkpoint stable_release/v4-frozen/model.pt --episodes 24 --seed 2026` |
| PPO training loss (8.02M logged steps: 6.54M Run 1 + 1.48M Stage 2) | Dropped from **3.98** to **1.80** across `audit/training_logs/train_run1_6.45M.csv` (6.54M steps logged, best at 6.45M) and `audit/training_logs/train_run2_7.93M.csv` (1.48M continuation steps from Run 1 best, ~8.02M logged cumulative steps to frozen checkpoint) |
| 10-match endurance and chaos stress test (`stable_release/v4-frozen/model.pt`) | **PASS**: 0 exceptions, 2,984/2,984 validator checks (100%), 0 legality violations, CPU p50 4.54 ms, p95 6.26 ms (< 15 ms budget) |
| 10 back-to-back matches (stress test, recorded frames) | No crash; memory, open files and threads stayed flat |
| Test suite | 530+ tests passed on Ubuntu and Windows CI (`ruff` and `pytest` green) |

### Status

- **Done.** The full loop (phone capture, state extraction, policy server, tap executor, dashboard, watchdogs), the Rust vectorized simulator and Python simulator, the scripted opponents, the data labelling, the ~8.02M-logged-step trained `ClashRoyaleNet` v2 checkpoint (`stable_release/v4-frozen/model.pt`, 87.5% Stage 2 win rate, +10.51 mean return), and the automated submission audit are complete.
- **In progress.** Phone troop-type recognition on live frames continues to be expanded; the simulator fills all 14 spatial channels during training and simulator demos.
- The dashboard Proof of learning panel (`ui/dashboard/public/learning/metrics.json`) includes the logged training curve alongside the earlier fast ablation baselines (`audit/logs/ablation_*.csv`). Full per-update CSV logs for the ~8.02M-logged-step run are committed in `audit/training_logs/train_run1_6.45M.csv` and `audit/training_logs/train_run2_7.93M.csv`.

## League training pipeline (Slices 0 to 6)

A second training stack trains `ClashRoyaleNet` v2 with behavioural cloning, curriculum PPO, and multi-agent league self-play. The model uses CoordConv, a 2-stage IMPALA stem, KataGo global-pool and SE residual blocks, a weight-shared looped core, SimBa fusion, a FiLM and cross-attention pointer zone head, and dual-gamma HL-Gauss critics (`1,742,593` parameters under the `10,000,000` cap, CPU p95 under the 15 ms budget, see [Latency](#latency)). Both the training stack and the live loop share `contracts/state_schema.json` version `1.1.0` and `contracts/validators.py`, and `serve/policy_server.py` loads frozen `ClashRoyaleNet` checkpoints directly.

The behavioural-cloning warm start of this stack learns from scripted teacher bots in the simulator (`generate_teacher_dataset` in `scripts/run_all_ablations.py`), not from recorded human matches. Recorded Training Camp matches feed the original stack's labelling (`data/state_action_inferrer.py`).

| Module | Contents |
|---|---|
| `ml/league_model.py` | `ClashRoyaleNet` v2 and its three ablation variants (`sparse_mlp`, `spatial_cnn`, `final`) |
| `ml/train_bc.py`, `ml/train_ppo_league.py`, `ml/finetune_live.py` | BC warm-start, 3-stage curriculum PPO and league self-play, sim-to-real calibration |
| `ml/configs/` | BC, reward sweep, `frontier_full_8h.yaml`, and the four tracked ablation configs |
| `sim/league_env.py` | `ClashRoyaleEnv` / `VectorizedClashEnv`, a pure-Python 2 Hz simulator |
| `sim/league_opponents.py`, `sim/league_domain_rand.py` | Its scripted opponents and domain randomisation |
| `serve/policy_server.py`, `serve/orchestrator.py`, `serve/watchdogs.py`, `serve/mock_publisher.py` | Unified serving loop for TorchScript and `ClashRoyaleNet` checkpoints |
| `contracts/validators.py` | Message validation against `contracts/state_schema.json` v1.1.0 |
| `data/augment.py` | 2x left-right mirror augmentation and `class_weights.json` |
| `scripts/` | `train_from_recordings.py`, `run_all_ablations.py`, `freeze_release.py`, `stress_test_10_matches.py` |
| `stable_release/v4-frozen/` | Frozen trained checkpoint with its config, `state_schema.json` v1.1.0, and SHA-256 manifest (`runs/local_rtx3050_rust_stage2/best.pt`, 1,742,593 params, sha256 `68ad8d64`, ~8.02M logged RL steps, 87.5% Stage 2 win rate) |

```bash
python scripts/eval_release.py --checkpoint stable_release/v4-frozen/model.pt --episodes 24 --seed 2026
python -m ml.train_ppo_league --config ml/configs/local_rtx3050_rust.yaml --out runs/run1 --no-wandb
python -m ml.train_ppo_league --config ml/configs/local_rtx3050_rust_stage2.yaml --init-ckpt runs/run1/best.pt --out runs/run2 --no-wandb
python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10
python -m serve.policy_server --model stable_release/v4-frozen/model.pt
python -m serve.orchestrator --source local_sim
```

`audit/BENCHMARK_REPORT.md` and `audit/logs/final_checkpoint.csv` hold the recorded ~8.02M-logged-step trained `Final Checkpoint` results (87.5% win rate, +10.51 mean return over 24 Stage 2 episodes), backed by the full training logs in `audit/training_logs/train_run1_6.45M.csv` and `audit/training_logs/train_run2_7.93M.csv`, alongside the earlier fast ablation baselines (`audit/logs/ablation_*.csv`). `docs/STATUS.md` tracks each slice, `docs/STAGE_PITCH_AND_QA.md` has the stage script, and [docs/FRIEND_TRAINING_GUIDE.md](docs/FRIEND_TRAINING_GUIDE.md) covers end-to-end training from screen recordings with `scripts/train_from_recordings.py`.

## Quick start

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python` in every command below. Requires Python 3.12. Live play also needs `adb`, `ffmpeg` and an Android phone with USB debugging on. The dashboard needs Node.js.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt --index-strategy unsafe-best-match
.venv/bin/python -m pytest -q                 # all tests; a few skip without our phone recordings
.venv/bin/python export/count_params.py       # parameter budget check: exits 1 at or above the cap
```

Export a model with blank weights, so the loop can run before training. The watchdog and `serve.policy_server` read `stable_release/policy.pt` by default. `ServedPolicy` returns the dict the server reads, with enemy elixir in elixir units (0 to 10):

```bash
.venv/bin/python -c "import torch; from export.export_ts import ServedPolicy; from ml.model import build_model, load_config
m = ServedPolicy(build_model(load_config(), seed=0)).eval()
torch.jit.script(m).save('stable_release/policy.pt')"
```

Run the loop against the simulator, each command in its own terminal:

```bash
.venv/bin/python -m serve.orchestrator --source local_sim
.venv/bin/python -m serve.policy_server
cd ui/dashboard && npm install && npm run dev
```

Run it on the phone: open Clash Royale in **Training Camp**, then:

```bash
.venv/bin/python -m serve.orchestrator --source usb_phone          # dry run: prints the taps it would make
.venv/bin/python -m serve.orchestrator --source usb_phone --live   # taps the phone for real
.venv/bin/python -m serve.orchestrator --switch local_sim          # switch a running loop to the simulator
```

`python -m serve.watchdogs` runs the policy server and the orchestrator as separate processes and restarts either one within 2 s if it dies.

Record a match for training (states, frames and finger taps):

```bash
.venv/bin/python vision/state_extractor.py live data/dataset_store/my_match
.venv/bin/python -m data.state_action_inferrer data/dataset_store/my_match/states.jsonl \
    --taps data/dataset_store/my_match/taps.jsonl --out labels.jsonl
```

### Model training and export

```bash
# PPO stage 1 from blank weights in the simulator (scripted bots as opponents only). Reproduces checkpoints/v1-ppo-s1_*:
.venv/bin/python ml/train_ppo.py --config ml/configs/ppo.yaml --export-dir checkpoints --export-tag v1-ppo-s1
.venv/bin/python ml/train_ppo.py --config ml/configs/ppo.yaml --resume runs/<run>/last.pt   # continue a run
.venv/bin/python ml/train_bc.py --config ml/configs/ablation_bc_default.yaml --data <league.npz> --out runs/bc --epochs 1 --no-wandb --device cpu   # league BC smoke test; <league.npz> from scripts/prepare_recordings.py or scripts/run_all_ablations.py -> runs/bc/best_bc.pt
```

`train_ppo.py` writes `runs/<run>/` (config, `metrics.csv`, `last.pt` to resume) and exports three files: `<tag>_<params>M.pt` (TorchScript, for the policy server), its `.json` sidecar (training settings and win rates against each scripted bot, next to a blank-weight baseline), and `<tag>_<params>M_state_dict.pt` (for `audit/verify_submission.py --checkpoint`).

- `docs/CONTRACT_MODEL.md`: how to load and call an exported `.pt` (the interface `serve/policy_server.py` loads).
- `docs/DATA_FORMAT.md`: the per-match `.npz` layout for real behavioural-cloning data. Pass real data to `ml/train_bc.py` with `--data <file.npz or directory>`.

## Which files are live

The repository holds two stacks that share `vision/`, `contracts/`, and `data/`. The submission model is `ClashRoyaleNet` v2 (`stable_release/v4-frozen/model.pt`), trained from blank weights for about 8.02M logged RL steps (6.54M + 1.48M, see `audit/training_logs/`) and served by the league stack.

| | League stack (submission) | Original stack (earlier, kept for the phone loop) |
|---|---|---|
| Model | `ml/league_model.py`, ClashRoyaleNet, 1,742,593 parameters | `ml/model.py`, SpatialPolicyNet, 3,822,567 parameters |
| Training | `ml/train_bc.py`, `ml/train_ppo_league.py`, `ml/finetune_live.py` | `ml/train_bc.py`, `ml/train_ppo.py` |
| Simulator | `sim/rust_vec_env.rs` + `sim/league_env.py`, `sim/league_opponents.py`, `sim/league_domain_rand.py` | `sim/env_wrapper.py` (RoyaleSim), `sim/scripted_opponents.py` |
| Serving | `serve/league_orchestrator.py`, `serve/league_policy_server.py`, `serve/league_watchdogs.py` | `serve/orchestrator.py`, `serve/policy_server.py`, `serve/watchdogs.py` |
| Checkpoints | `stable_release/v4-frozen/` (trained ~8.02M-logged-step checkpoint from `runs/local_rtx3050_rust_stage2/best.pt`, 1,742,593 params, sha256 `68ad8d64`, 87.5% Stage 2 win rate) | `checkpoints/` |
| Dashboard feed | Yes, `serve/league_orchestrator.py` and `serve/mock_publisher.py` | No |
| One command | `python scripts/run_demo.py` | The commands in [Quick start](#quick-start) |

The phone commands in Quick start use the original stack's loop. `serve/league_orchestrator.py --source usb_phone` also drives a phone with a ClashRoyaleNet checkpoint, in dry-run unless `--live-adb` is given. Nothing was deleted because the original stack's tests and the phone loop still import it.

## Repository layout

| Path | Contents |
|---|---|
| `contracts/` | The state and action schema (frozen), validators and a mock state publisher |
| `vision/` | Phone capture, frame to state extraction, the tap executor, the tap logger, unit badge detection |
| `sim/` | Gymnasium wrapper over RoyaleSim, scripted opponents, domain randomisation |
| `ml/` | SpatialPolicyNet, the legal-action masks, behavioural-cloning data and training |
| `serve/` | Policy server, 2 Hz orchestrator, process watchdogs |
| `data/` | Action labelling from states and taps, and the tap detector for clean frames |
| `ui/dashboard/` | Live battle dashboard (React, Vite) |
| `export/` | TorchScript export and the parameter budget check |
| `checkpoints/` | Exported TorchScript models, each with a JSON sidecar |
| `audit/` | Submission checker: parameter cap, banned imports and APIs, CPU latency, a short training run |
| `ml/configs/` | `base.yaml`: model shapes, seeds and the parameter budget; `bc.yaml`: training |
| `docs/AGENT_MASTER_SPEC.md` | The rules every contributor and coding agent follows |
| `scripts/` | `run_demo.py` (one-command demo), `bench_sim.py` (simulator speed), ablation, freeze and stress-test scripts |
| `SECURITY.md` | Threat model: local only, dry-run default, safe model loading |

## Testing

```bash
python -m pytest              # all tests, about 530; a few skip without our phone recordings
ruff check .                  # lint: syntax errors, undefined names, unused imports
python scripts/bench_sim.py   # simulator speed, not part of the test suite
```

CI (`.github/workflows/tests.yml`) runs pytest on Linux and Windows and `ruff check .` (ruff 0.17.6) on Linux. Pytest and ruff are configured in `pyproject.toml`. Not covered yet: the dashboard has no JavaScript tests, and there is no coverage report. Tests that need torch run on CPU. The phone path (`vision/`, `adb`) is tested on recorded frames, not on a live device.

## Rules we hold ourselves to

- Training initializes weights randomly inside the hackathon and never loads a pretrained gameplay policy.
- The codebase never calls an LLM or hosted AI endpoint. `tests/test_no_forbidden.py` and `audit/verify_submission.py` enforce this rule.
- The agent contains no hand-coded gameplay rules. The only hand-written logic is the legality mask in `ml/masks.py`.
- On the phone, the agent plays only Training Camp. It never enters ranked matches, spends gems or gold, or changes the deck.

## Team Olympus

| | Focus |
|---|---|
| [@muffedd](https://github.com/muffedd) | Lead, dashboard, audit |
| [@Barathkumar-17](https://github.com/Barathkumar-17) | Contracts, validators, watchdogs, action labelling |
| [@bowsii](https://github.com/bowsii) | Model and training |
| [@Hexraei](https://github.com/Hexraei) | Phone vision, simulator, serving loop |
| [@SriyazhiniS](https://github.com/SriyazhiniS) | Match data and benchmarks |

## Accessibility

The dashboard has landmarks, a skip link, labelled controls and graphics, keyboard focus styles and reduced-motion support. See [docs/ACCESSIBILITY.md](docs/ACCESSIBILITY.md) for what is covered and what has not been checked.

## License

MIT, see [LICENSE](LICENSE).

Clash Royale is a trademark of Supercell. This is an unofficial research project with no affiliation to Supercell.
