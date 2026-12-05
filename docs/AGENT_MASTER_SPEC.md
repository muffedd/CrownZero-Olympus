# AGENT_MASTER_SPEC: PS-AI-02 (From-Scratch Clash Royale Deep Learning Agent)

Read this file before writing any code, running any scraper, or launching any training job. Every agent (Claude Duet, Instinct, Muse, Grokbot, and local coding agents) must obey this contract verbatim.

## 1. Non-negotiable hackathon rules (rubric compliance)
- **Zero pre-trained gameplay policies.** Policy weights must initialize randomly inside the 24-hour window.
- **Zero external AI APIs at inference or training time.** No LLM calls, no hosted inference endpoints.
- **Zero hardcoded gameplay heuristics.** Never write `if enemy_at_bridge: play_valkyrie()` rules. Only standard RL legality masking (blocking cards above current elixir and illegal enemy-side troop tiles) is allowed.
- **Strict parameter cap:** `sum(p.numel() for p in model.parameters()) < 10_000_000` (target 1.5M to 4.5M).
- **Hard time gates:** Core build completes at Hour 16 (`stable_release/v3-beast`). Hard code freeze locks at Hour 18 (`stable_release/v4-frozen`). Zero new features after Hour 18.

## 2. Canonical repository layout (strict ownership, zero collisions)
```text
clash-ai/
  contracts/
    state_schema.json          # FROZEN at Hour 2 (Owner: Bharat)
    validators.py              # Pydantic + NumPy checks (Agent 1 -> Bharat)
  sim/
    env_wrapper.py             # Vectorized Gym env over open-source simulator (Owner: Naveen)
    scripted_opponents.py      # Passive, Bridge-Spam, Beatdown, Spell-Cycle (Agent 5 -> Naveen)
    domain_rand.py             # Troop dropout, tile jitter, ADB delay wrapper (Agent 5 -> Naveen)
  vision/
    phone_capture.py           # USB Android scrcpy/adb frame grabber (Owner: Naveen)
    state_extractor.py         # Frame -> canonical [14,16,12] + [20] tensor (Owner: Bharat)
    adb_executor.py            # Action zone -> real screen tap coordinates (Owner: Naveen)
  data/
    youtube_pipeline/          # Uncut single-deck YouTube scraper & frame extractor (Claude Duet + Instinct)
    action_inferrer.py         # Hand-slot disappearance + spawn ring -> (state, action) (Bharat + Arne)
    augment.py                 # Left-right arena flip + wait/play balancer (Agent 3 -> Arne)
    dataset_store/             # Hosted on Muse (126 GB storage) + synced subsets to cloud GPU
  ml/
    model.py                   # <4.5M Spatial CNN + GRU + 2 Factored Heads + Aux Heads (Owner: Bausic)
    train_bc.py                # Stage 0: Behavioral cloning warm-start from blank weights (Owner: Bausic)
    train_ppo_league.py        # Stage 1-3: Curriculum PPO + Main vs 2 Exploiters (Owner: Bausic)
    finetune_live.py           # Slice 4: 15-min sim-to-real calibration on USB phone states (Owner: Bausic)
    configs/                   # YAML configs for all 4 W&B ablation runs (Owner: Bausic)
  serve/
    policy_server.py           # Local CPU/ONNX inference server (<15ms p95) (Owner: Naveen)
    orchestrator.py            # 2 Hz loop + 1-click USB Phone <-> Local Sim switch (Owner: Naveen)
    watchdogs.py               # Process isolation + auto-restart + 150ms frame fallback (Owner: Bharat)
  ui/
    dashboard/                 # React/Streamlit AlphaGo-style heatmap + win-prob bar (Agent 2 -> You)
  audit/
    verify_submission.py       # Param count, heuristic grep, latency p95, W&B export (Agent 4 -> Bharat)
  stable_release/
    v1-slice/                  # Read-only snapshot at Hour 6
    v2-coherent/               # Read-only snapshot at Hour 11
    v3-beast/                  # Read-only snapshot at Hour 16 (CORE COMPLETE)
    v4-frozen/                 # Read-only snapshot at Hour 18 (HARD FREEZE)
```

## 3. Infrastructure and agent routing map
- **Paid High-CPU Cloud GPU (16-32 vCPUs + RTX 4090/A100, inside `tmux`):** Runs all heavy PPO + Multi-Agent League Self-Play rollouts and final checkpoint exports. Owner: Bausic + You.
- **Claude Duet (Cloud + Browser + Autonomous Colab):**
  1. Scrapes strictly filtered, uncut, 1x-speed, no-facecam pro YouTube gameplay matching the locked 8-card deck (`contracts/state_schema.json`).
  2. Launches independent Google Colab notebooks for parallel reward-weight ablations and lightweight vision-model training.
- **Instinct (Video Download + Frame Extraction):**
  1. Downloads queued YouTube pro videos in parallel, crops to clean 16:9 or 9:16 arena viewport, extracts frames at 2 FPS, removes jump cuts/overlays, and pushes compressed frame packs to Muse.
- **Muse (8 GB RAM, 126 GB Storage):**
  1. Acts as the central Dataset Vault (raw videos, extracted frames, cleaned `.npz` trajectories, W&B log backups, and recorded human matches).
  2. Runs lightweight CPU jobs: horizontal-flip data augmentation, class-balance sampling, schema integrity checks, and small Behavioral Cloning smoke tests.
  3. **Hard rule:** Never run 64-worker RL rollouts or heavy CNN training on Muse (8 GB RAM OOM risk).
- **Grokbot (Parallel Background Coding & QA):**
  1. Generates isolated code modules on feature branches (`contracts/validators.py`, `sim/scripted_opponents.py`, `data/augment.py`, `audit/verify_submission.py`, `ui/dashboard/`).
  2. Never pushes directly to `main` or touches `stable_release/`.

## 4. Data rules for YouTube pro gameplay (strict filter)
Only ingest a YouTube video into `data/dataset_store/` if it passes ALL 5 filters:
1. Matches the locked 8-card deck (or at least 6 of 8 exact cards) in `state_schema.json`.
2. Zero facecam covering the bottom 4-card hand bar, elixir bar, or princess towers.
3. Uncut 1x real-time match speed (reject edited montage highlights and 2x speed clips).
4. Clean resolution >= 720p with readable card icons and tower HP bars.
5. Actions extracted via **hand-slot disappearance + troop spawn detection within 1.0s** and spot-checked for >= 85% accuracy on 20 random frames by Arne before training.

## 5. Slice dependency graph (strict execution order)
- **Slice 0 (0-2h):** Freeze `state_schema.json` -> Boot simulator + USB 5G phone + Cloud GPU -> Start YouTube scraper (Claude Duet/Instinct) -> Vault ready on Muse.
- **Slice 1 (2-6h):** Dummy blank-weight `.pt` runs live end-to-end (Phone -> Vision -> Policy -> ADB -> UI) + 35-50 human matches recorded + clean YouTube batch #1 extracted. **Tag `v1-slice`.**
- **Slice 2 (6-11h):** Behavioral cloning warm-start (human + clean YouTube trajectories) -> PPO Stage 1 (Passive) & Stage 2 (Bridge-Spam/Beatdown) -> Vision hardened -> 1-click Phone/Sim switch live. **Tag `v2-coherent`.**
- **Slice 3 (11-16h):** 4-frame stacking + Aux Heads (Win-Prob, Enemy Elixir) + Domain Randomization + Multi-Agent League Self-Play (Main vs 2 Exploiters) + all 4 W&B ablations exported. **Tag `v3-beast` (CORE COMPLETE).**
- **Slice 4 (16-18h):** Capture 10 real USB phone matches -> 15-min sim-to-real calibration pass -> Fix vision edge cases. **Tag `v4-frozen` (HARD FREEZE).**
- **Slice 5 (18-22h):** 10-match live endurance test, Friendly Battle unseen-deck test, chaos failover drill, `audit/verify_submission.py` pass.
- **Slice 6 (22-24h):** Mirror `v4-frozen` to 2 laptops + 2 phones, record 60s unedited backup clip, submit at Hour 23:15.
