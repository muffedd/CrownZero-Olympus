# CrownZero

**Team Olympus** · Clash of Commits (MLH) · PS-AI-02

A compact deep learning agent, built from blank weights, that plays Clash Royale on a real Android phone in real time.

| | |
|---|---|
| Model | `ClashRoyaleNet` v2 (**1,742,593 parameters**, cap: 10,000,000) and `SpatialPolicyNet` (3,822,567 parameters) |
| Inference | Laptop CPU, 2 decisions per second (CPU p95 budget: under 15 ms; see [Latency](#latency)) |
| Shipped checkpoint | `stable_release/v4-frozen/` is untrained frontier-model init (`runs/v2_frontier_init.pt`), origin not confirmed. It is not a trained policy. |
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

Open http://127.0.0.1:8080 (the script opens it for you). Ctrl+C stops everything. The demo plays `stable_release/v4-frozen/model.pt`. That is untrained frontier-model initial weights (runs/v2_frontier_init.pt), 1,742,593 params, origin not yet confirmed, not a trained policy, so expect weak play. `python scripts/run_demo.py --check` only checks that the files are in place.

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

Every message between processes follows `contracts/state_schema.json` (v1.1.0) and is checked by `contracts/validators.py`. A malformed message raises an error; it is never silently fixed.

- **State:** `spatial_grid [14,16,12]`, the last 4 frames stacked to 56 channels for the model, plus `global_vector [20]`.
- **Action:** `action_card_slot` 0 to 4 (0 = wait) and `action_zone_xy = [row 0-7, col 0-11]`, with row 0 at the enemy end. Troops may go only on our half of the arena, rows 4 to 7. Spells may go anywhere.
- **Deck:** Knight, Archers, Giant, Musketeer, Valkyrie, Minions, Fireball, Arrows.

## Architecture (`ClashRoyaleNet` v2)

`ml/league_model.py` builds `ClashRoyaleNet` v2 (`variant="final"`, **1,742,593 parameters**, CPU p95 budget under 15 ms, see [Latency](#latency)) from blank random weights. Every layer is pure PyTorch with standard `-1e9` legality masking.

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

Inside Stage 3 (`ml/train_ppo_league.py`), the policy progresses through three opponent stages and a Dactyl domain randomization ramp while optimizing the 2026 frontier RL objective:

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

## Latency

CPU p95 budget is under 15 ms across 500 forward passes (`audit/verify_submission.py`). Last recorded runs: 7.95 ms (earlier model revision, machine not recorded) and 16.43 ms (current model, machine not recorded, default threads, `audit/BENCHMARK_REPORT.md`). Latency depends on the machine and thread count, so re-measure on the demo laptop before quoting a number.

## Training

- **Teammate recording pipeline.** See [docs/FRIEND_TRAINING_GUIDE.md](docs/FRIEND_TRAINING_GUIDE.md) for the copy-pasteable guide to training `ClashRoyaleNet` v2 from `.mp4`, `.mkv`, or `.mov` screen recordings using `scripts/train_from_recordings.py`.
- **Imitation learning.** Matches we recorded in Training Camp become `(state, action)` labels. The card comes from the hand and elixir changes (`data/state_action_inferrer.py`). The zone comes from the finger-tap log recorded with each match (`vision/tap_logger.py`).
- **Reinforcement learning.** `sim/env_wrapper.py` wraps the open-source [RoyaleSim](https://pypi.org/project/royalesim/) engine as a Gymnasium environment, with the same state and action as the phone. The opponents are scripted bots: random, passive, bridge spam and heavy beatdown, in `sim/scripted_opponents.py`. Scripted bots are used only as opponents and never inside the agent. Domain randomisation adds troop dropout, tile jitter and tap delay, so the policy does not overfit to the simulator.

## Measured results

All measurements below are our own, on an RTX 5050 laptop with a 16-core CPU. Inference runs on the CPU.

| What | Result |
|---|---|
| Real card play on a phone (Training Camp) | Valkyrie played to zone [5, 5]; it landed within about 1 tile and elixir dropped from 10 to 6 |
| State extraction on a live match | 124 of 124 states passed the contract checks (61 s recording) |
| Deck recognition | All 8 cards read correctly from a live hand |
| Simulator speed | Earlier README figure: 14,000 to 20,000 steps/s with 64 environments, about 3,500 with one. No script in the repo backed it, so treat it as unverified. Measure it with `python scripts/bench_sim.py` |
| SpatialPolicyNet forward pass | p95 2.3 to 2.6 ms, laptop under heavy load, 4 threads |
| State to action, full processes | p95 4.0 ms (max 38 ms) |
| Policy server killed | Actions back in 1.0 to 1.5 s |
| USB cable pulled mid-match | Back 1.0 s after it is plugged in again |
| Phone ↔ simulator switch | Median 1.43 s to the phone, 0.56 s to the simulator |
| 10 back-to-back matches (stress test, recorded frames) | No crash; memory, open files and threads stayed flat |
| Test suite | 278 passed; 3 more run only with our phone recordings |

### Status

- **Done:** the full loop (phone capture, state extraction, policy server, tap executor, dashboard, watchdogs), the simulator environment, the scripted opponents, the data labelling and the model.
- **In progress:** training the policy, and reading troop types from the phone. The live state does not yet carry troop positions, so the troop channels of the grid are empty on the phone. The simulator fills them.
- The dashboard's *Proof of Learning* panel shows real logged curves from the league stack's fast run below. Those curves come from an earlier quick test of the pipeline on the old simulator, not a trained model: each ablation logged 256 steps over 1 to 5 evaluation episodes.

## League training pipeline (Slices 0 to 6)

A second, self-contained training stack trains `ClashRoyaleNet` v2 (CoordConv, 2-stage IMPALA stem, KataGo global-pool/SE residual blocks, weight-shared looped core, SimBa fusion, FiLM + cross-attention pointer zone head, and dual-gamma HL-Gauss critics, `1,742,593` parameters under the `10,000,000` cap, CPU p95 budget under 15 ms) with behavioural cloning, curriculum PPO, and multi-agent league self-play. Both the training stack and the live loop share `contracts/state_schema.json` version `1.1.0` and `contracts/validators.py`, and `serve/policy_server.py` loads frozen `ClashRoyaleNet` checkpoints directly.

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
| `stable_release/v4-frozen/` | Frozen checkpoint with its config, `state_schema.json` v1.1.0, and SHA-256 manifest. Untrained frontier-model init (`runs/v2_frontier_init.pt`), 1,742,593 params, origin not confirmed |

```bash
python scripts/run_all_ablations.py --fast --force-freeze     # ~2 min CPU: baselines, BC, 4 ablations, dashboard export, freeze, audit
python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10
python -m serve.policy_server --model stable_release/v4-frozen/model.pt
python -m serve.orchestrator --source local_sim
```

`audit/BENCHMARK_REPORT.md` and `audit/logs/` hold the results of the fast run. `docs/STATUS.md` tracks each slice, `docs/STAGE_PITCH_AND_QA.md` has the stage script, and [docs/FRIEND_TRAINING_GUIDE.md](docs/FRIEND_TRAINING_GUIDE.md) covers end-to-end training from screen recordings with `scripts/train_from_recordings.py`.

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
.venv/bin/python ml/train_bc.py --config ml/configs/bc.yaml --max-minutes 2      # blank-weight BC smoke test on synthetic data -> runs/
.venv/bin/python export/export_ts.py --ckpt runs/<run>/best.pt --tag bc-<run>   # export trained weights -> checkpoints/
```

`train_ppo.py` writes `runs/<run>/` (config, `metrics.csv`, `last.pt` to resume) and exports three files: `<tag>_<params>M.pt` (TorchScript, for the policy server), its `.json` sidecar (training settings and win rates against each scripted bot, next to a blank-weight baseline), and `<tag>_<params>M_state_dict.pt` (for `audit/verify_submission.py --checkpoint`).

- `docs/CONTRACT_MODEL.md`: how to load and call an exported `.pt` (the interface `serve/policy_server.py` loads).
- `docs/DATA_FORMAT.md`: the per-match `.npz` layout for real behavioural-cloning data. Switch from synthetic to real data with `synthetic: false` and `data_dir` in `ml/configs/bc.yaml`.

## Which files are live

The repository holds two stacks that share `vision/`, `contracts/` and `data/`. The submission model is **ClashRoyaleNet**, built and served by the league stack. The shipped checkpoint is untrained.

| | League stack (submission) | Original stack (earlier, kept for the phone loop) |
|---|---|---|
| Model | `ml/league_model.py`, ClashRoyaleNet, 1,742,593 parameters | `ml/model.py`, SpatialPolicyNet, 3,822,567 parameters |
| Training | `ml/train_bc_league.py`, `ml/train_ppo_league.py`, `ml/finetune_live.py` | `ml/train_bc.py`, `ml/train_ppo.py` |
| Simulator | `sim/league_env.py`, `sim/league_opponents.py`, `sim/league_domain_rand.py` | `sim/env_wrapper.py` (RoyaleSim), `sim/scripted_opponents.py` |
| Serving | `serve/league_orchestrator.py`, `serve/league_policy_server.py`, `serve/league_watchdogs.py` | `serve/orchestrator.py`, `serve/policy_server.py`, `serve/watchdogs.py` |
| Checkpoints | `stable_release/v4-frozen/` (untrained frontier-model initial weights (runs/v2_frontier_init.pt), 1,742,593 params, origin not yet confirmed, not trained) | `checkpoints/` |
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

CI (`.github/workflows/tests.yml`) runs pytest on Linux and Windows. Run `ruff check .` yourself: it passes today, but CI does not run it yet. Pytest and ruff are configured in `pyproject.toml`. Not covered yet: the dashboard has no JavaScript tests, and there is no coverage report. Tests that need torch run on CPU. The phone path (`vision/`, `adb`) is tested on recorded frames, not on a live device.

## Rules we hold ourselves to

- Weights are initialised randomly inside the hackathon. No pretrained gameplay policy is ever loaded.
- No LLM or hosted AI endpoint is called. `tests/test_no_forbidden.py` and `audit/verify_submission.py` check the code for this.
- No gameplay rules in the agent. The only hand-written logic is the legality mask in `ml/masks.py`.
- On the phone the agent plays only Training Camp. It never enters ranked, never spends gems or gold and never changes the deck.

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
