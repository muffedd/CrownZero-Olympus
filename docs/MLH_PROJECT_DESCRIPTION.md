# Clash AI

## Tagline

A from-scratch 888,521-parameter neural policy that plays Clash Royale on local CPU in under 15 milliseconds per decision with zero hardcoded gameplay rules.

## Short pitch

Clash AI is a deep reinforcement learning agent built for the Clash of Commits PS-AI-02 challenge. We initialize every policy weight at random and train the policy network through Behavioral Cloning warm-start, Curriculum Proximal Policy Optimization, Domain Randomization, and Multi-Agent League Self-Play. At runtime, the orchestrator runs on local CPU at 2 Hz and drives either a USB 5G Android phone or a local Clash Royale simulator with one-click failover and an offline React heatmap dashboard.

## Inspiration

In Clash Royale, an agent makes a decision every 500 milliseconds across 5 card choices and 96 arena placement tiles while opponent elixir and cards remain hidden. Rule-based bots and large language model wrappers bypass real learning by hardcoding counter plays, loading pretrained gameplay weights, or calling remote AI APIs. PS-AI-02 forbids all three shortcuts. The challenge enforces a 10,000,000-parameter cap, a 15-millisecond CPU p95 latency ceiling, and a 24-hour training window. We built Clash AI to satisfy every rule and prove compliance with an automated audit script that anyone can run on a laptop.

## What it does

Clash AI reads a Clash Royale match at 2 Hz, selects a card and placement tile with a compact neural network, and streams live decision data to an offline browser dashboard.

- **Unified arena state.** Both the Python simulator and the Android vision pipeline emit the same 14-channel, 16-by-12 spatial grid and 20-float global state array defined in `contracts/state_schema.json`. Channels 0 through 5 hold friendly unit health across six tactical archetypes, and channels 6 through 11 hold enemy unit health across those same six archetypes. Channel 12 holds tower health, and channel 13 holds the binary troop placement mask. Because enemy units map to universal archetypes rather than card IDs, the policy network processes unseen opponent cards without retraining.
- **Factored tactical policy.** The policy network stacks 4 consecutive frames into 56 spatial channels so the first convolutional layer reads unit motion across a 2-second window. A residual convolutional backbone downsamples the 16-by-12 grid to 8-by-12, and a 256-unit residual gated recurrent unit tracks longer match tempo. Head 1 selects wait or hand slots 0 through 3. Head 2 predicts 96 tactical placement zones conditioned on the chosen card embedding through Feature-wise Linear Modulation.
- **Standard legality masking.** Before softmax, the policy network sets logits to `-1e9` for cards that cost more than current elixir and for enemy-half tiles on non-spell troops. Spells keep all 96 tiles unmasked. The policy network learns when to wait, which card to play, and where to place it from training data.
- **Auxiliary prediction heads.** Two extra heads predict match win probability with binary cross-entropy loss and hidden enemy elixir from 0.0 to 10.0 with mean squared error loss.
- **USB 5G phone control with one-click failover.** The orchestrator runs at 2 Hz against either a USB 5G Android phone via scrcpy capture and calibrated Android Debug Bridge taps or the local Python simulator. A toolbar button switches between the USB phone and the local simulator in one click without restarting the dashboard.
- **Offline React heatmap dashboard.** The browser interface connects over local WebSocket at `ws://127.0.0.1:8765`. It displays the 8-by-12 placement probability heatmap, the top 3 candidate plays, the win-probability bar, the estimated enemy elixir gauge, a latency sparkline, and the Proof of Learning ablation curves.

## How we built it

We structured Clash AI as six modular packages bound by one frozen schema in `contracts/state_schema.json` and checked at runtime by `contracts/validators.py`.

1. **Fast physics simulator and scripted opponents.** We built a 2 Hz Gymnasium Clash Royale simulator in `sim/env_wrapper.py` that reaches 5,864 steps per second in raw execution. We paired the simulator with four benchmark opponents in `sim/scripted_opponents.py`: RandomBot, PassiveBot, BridgeSpamBot, and HeavyBeatdownBot.
2. **Compact from-scratch policy network.** We implemented `ml/model.py` in pure PyTorch with 888,521 trainable parameters. The saved checkpoint occupies 3,574,249 bytes on disk and fits inside CPU L2 and L3 cache. Staying under 9 percent of the 10,000,000-parameter cap keeps CPU inference under 15 milliseconds and increases reinforcement learning rollout speed.
3. **Multi-stage training pipeline.** Stage 0 in `ml/train_bc.py` initializes blank weights and runs Behavioral Cloning warm-start on warmup trajectories doubled by `data/augment.py`. That augmentation script mirrors each arena frame left to right, remaps tactical column `c` to `11 - c`, swaps left and right princess tower health slots, and writes inverse-frequency wait-versus-play weights to `class_weights.json`. Stages 1 and 2 in `ml/train_ppo_league.py` run Curriculum Proximal Policy Optimization against scripted opponents. Stage 3 wraps the simulator with `sim/domain_rand.py`, which injects 10 to 15 percent unit dropout for 1 to 2 ticks, Gaussian tile jitter up to 1.5 tiles, plus or minus 0.5 elixir reading noise, and 300 to 600 milliseconds of Android Debug Bridge action lag. Stage 3 also runs Multi-Agent League Self-Play where the Main agent trains against frozen historical snapshots and two Exploiter policies.
4. **USB phone capture and live calibration.** On physical Android hardware, `vision/phone_capture.py` reads frames over USB via scrcpy and Android Debug Bridge. Next, `vision/state_extractor.py` converts screenshots into canonical spatial and global tensors, and `vision/adb_executor.py` maps tactical grid cells to calibrated tap coordinates. A short calibration script in `ml/finetune_live.py` adapts the simulator checkpoint on recorded USB states.
5. **Process supervision and reproducible verification.** `serve/watchdogs.py` isolates capture, policy inference, tap execution, and the dashboard into separate OS process groups and restarts any crashed child in under 2 seconds. A 150-millisecond `FrameFallback` reuses the last validated frame if capture stalls. One command in `scripts/run_all_ablations.py` executes baselines, Behavioral Cloning, four controlled ablations, dashboard metric export, immutable SHA-256 freezing via `scripts/freeze_release.py`, and the compliance check in `audit/verify_submission.py`.

## Challenges we ran into

- **Preventing wait collapse during warm-start.** In Clash Royale, a player waits on 85 percent of 2 Hz ticks while elixir fills. Unweighted supervised training caused the blank policy network to select wait instead of playing cards. Inverse-frequency class weights in `data/augment.py` and 2x left-right arena mirroring fixed the imbalance.
- **Closing the gap between simulator and Android phone.** Live USB screen captures introduce missed troop detections, noisy elixir reads, and 300 to 600 milliseconds of Android Debug Bridge tap latency that do not occur in a clean simulator. Training inside `sim/domain_rand.py` prepared the policy network for dropout, coordinate jitter, elixir error, and delayed taps before live phone testing.
- **Meeting the 15-millisecond CPU latency budget with spatial accuracy.** Heavy vision backbones miss the CPU p95 ceiling on a laptop. Building a stride-paired residual convolutional network that downsamples 16-by-12 to 8-by-12 preserved exact tile alignment for the 96-zone head and kept p95 inference below 10 milliseconds.
- **Separating fast CPU verification from full GPU convergence.** Deep league self-play requires cloud GPU hours to reach high win rates against all opponents. In our 2-minute local CPU verification run with `--fast`, the final checkpoint reached a 0.3333 win rate across 6 episodes versus 0.1250 for Random across 4 episodes and 0.2500 for Scripted across 4 episodes. Those short CPU runs verify gradient learning, logging, freezing, and runtime contracts, while strong win rates require running the same `scripts/run_all_ablations.py --full` pipeline on a GPU host for larger rollout budgets.

## Accomplishments that we are proud of

Every measurement below comes from our automated test suite, 10-match stress test, and audit verifier on the frozen `stable_release/v4-frozen/` snapshot:

- **888,521 parameters.** The policy network uses 8.89 percent of the 10,000,000-parameter cap and stores weights in 3,574,249 bytes.
- **5,864 steps per second raw simulator throughput.** Fast Python simulation supports rapid ablation sweeps and high-volume reinforcement learning rollouts on local CPU hardware.
- **CPU p95 latency under 10 milliseconds.** The policy network measured 6.70 milliseconds p95 latency in the 10-match stress test and 9.96 milliseconds p95 latency across 500 forward passes in `audit/verify_submission.py`. Both results stay below the 15-millisecond ceiling.
- **3,836 of 3,836 validator checks passed.** Every state frame and action message in the 10-match endurance and noisy-vision stress test cleared strict schema, shape, range, and elixir legality validation with zero exceptions and zero illegal actions.
- **217 passing unit and integration tests.** The `pytest` suite verifies contracts, simulator physics, domain randomization, data augmentation, model shapes, training loops, watchdogs, and audit checks.
- **Zero audit violations and verified blank-weight learning.** `audit/verify_submission.py` scanned the abstract syntax trees of `ml/` and `serve/` and found 0 gameplay heuristics, 0 pretrained weight loaders, and 0 external AI API calls. In its 60-second blank-weight CPU smoke test, training loss dropped from 30.38 to 6.16e-6.
- **Immutable SHA-256 release freeze.** `scripts/freeze_release.py` locked `model.pt`, `config.yaml`, `state_schema.json`, and `manifest.json` with SHA-256 hashes and exported real ablation metrics to the offline React dashboard.

## What we learned

- **Frozen data contracts prevent integration failures.** Writing `contracts/state_schema.json` and `contracts/validators.py` first let simulator physics, phone vision, PyTorch training, and the React dashboard progress in parallel with zero tensor shape mismatches.
- **Automated audits replace verbal compliance claims.** Building `audit/verify_submission.py` to check abstract syntax trees, parameter counts, CPU p95 latency, and 60-second blank-weight loss reduction caught bugs early and gave judges an objective command to run.
- **Factored heads with legality masks accelerate exploration.** Splitting 480 joint actions into a 5-way card head and a card-conditioned 96-zone spatial head with `-1e9` legality masking eliminated wasted exploration on illegal moves without hardcoding tactics.
- **Hardware demos require process isolation and instant failover.** Running USB capture, inference, tap execution, and the dashboard in supervised process groups with a 150-millisecond frame fallback and one-click local simulator failover kept the live demo running during USB interruptions.

## What is next

- **Run full GPU league training.** Execute `python scripts/run_all_ablations.py --full --force-freeze` on a cloud GPU host to scale rollout volume beyond the 2-minute CPU baseline and measure converged win rates against all four scripted opponents and league exploiters.
- **Record larger live Android calibration sets.** Capture extended 2-frame-per-second Friendly Battle sessions over USB with `data/action_inferrer.py` and run `ml/finetune_live.py` across multiple arena themes and trophy brackets.
- **Generalize card embeddings across decks.** Replace fixed 8-card deck IDs with universal unit stat attributes so one policy network plays arbitrary Clash Royale decks without retraining.
- **Benchmark against human players.** Run multi-match Friendly Battles over USB Android Debug Bridge using the GPU-trained checkpoint and log win-probability calibration error and hidden enemy elixir estimation error.
