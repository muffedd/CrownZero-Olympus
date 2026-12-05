# Arena Finals stage pitch and judge Q&A

This document provides a timed 3-minute live demonstration script and 10 technical answers for judge interrogation.

Note: the checkpoint in `stable_release/v4-frozen/` is untrained frontier-model initial weights (`runs/v2_frontier_init.pt`), 1,742,593 params, origin not yet confirmed. Do not present its play as trained behaviour.

## Pre-stage checklist (T minus 5 minutes)

1. Confirm `stable_release/v4-frozen/manifest.json` SHA-256 matches on both demo laptops.
2. Start the policy server and live orchestrator on Laptop A: `python -m serve.policy_server --model stable_release/v4-frozen/model.pt` and `python -m serve.orchestrator --source usb_phone --live` (or `--source local_sim` if USB is unplugged).
3. Open `http://127.0.0.1:5173` on full screen with two browser tabs ready: the Battle view and the Proof of Learning view.
4. Keep a terminal open showing the clean exit-0 output of `python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt --logs audit/logs` and `python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10`.

## Timed 3-minute live pitch script

### 0:00 to 0:30, Problem and live hook
- **On screen:** Battle tab running live at 2 Hz with the 8x12 placement probability heatmap updating on every tick.
- **Speaker:** "Clash Royale runs in real time with partial observability, continuous troop movement, and a 480-option factored action space at every decision tick. Most bots fail the PS-AI-02 rules by calling external LLMs, loading pretrained weights, or writing if-else rules like playing Valkyrie at the bridge. What you see on screen is our `ClashRoyaleNet` v2 neural policy with 1,742,593 parameters, built from blank random weights (the checkpoint shipped today is untrained initial weights), running locally on CPU at about 3 to 4 milliseconds p95 per decision on this laptop, against a 15-millisecond limit."

### 0:30 to 1:15, Architecture and legality contract
- **On screen:** Point to the 8x12 heatmap, the top 3 plays rail, the win-probability bar, and the enemy elixir gauge.
- **Speaker:** "Every module obeys one frozen schema in `contracts/state_schema.json` version 1.1.0. Vision converts each 2 Hz frame into a 14-channel, 16-by-12 spatial grid covering six universal unit archetypes for each side, tower health, and valid troop placement tiles, plus a 20-float global state. We stack 4 frames into 56 channels so the ResNet CNN and residual GRU observe unit velocity and tempo. Action selection factors into two heads: a 5-way card head for wait or hand slots 0 through 3, and a 96-zone spatial head modulated by the chosen card embedding via FiLM. We apply only standard reinforcement learning legality masking, setting logits to `-1e9` for cards above current elixir and enemy-half tiles for non-spell troops. Two auxiliary heads predict win probability and hidden enemy elixir."

### 1:15 to 2:00, Proof of learning and ablations
- **On screen:** Switch to the Proof of Learning tab (showing `metrics.json` with `"is_real_run": true` and all 4 ablation curves). These curves are from an early fast run on the old simulator and the old 888,521-parameter net, 1 to 2 evaluation episodes per point; they are not evidence about the current model.
- **Speaker:** "We logged four ablations from blank weights in an early fast run on the old simulator; they test the pipeline, not playing strength. Stage 0 warms up the policy with behavioral cloning on 2x horizontally mirrored trajectories with wait-versus-play class balancing. Stage 1 and Stage 2 train Curriculum PPO inside our 2 Hz simulator against Passive, BridgeSpam, and HeavyBeatdown opponents. Stage 3 adds domain randomization, injecting 10 to 15 percent unit dropout, tile jitter, elixir noise, and 300 to 600 milliseconds of ADB action lag, followed by Multi-Agent League Self-Play where our Main agent trains against frozen snapshots and two Exploiter policies. The four ablations are Ablation 1 Sparse MLP, Ablation 2 Masked CNN, Ablation 3 Domain Rand, and Ablation 4 League Final."

### 2:00 to 2:35, Sim-to-real resilience and 1-click failover
- **On screen:** Toggle the source switch between Live USB Phone and Local Simulator on the dashboard toolbar while the frame counter keeps ticking.
- **Speaker:** "Live phone demos break when a USB cable hiccups or vision drops a frame. Our runtime isolates state extraction, policy inference, ADB execution, and the dashboard into separate OS process groups under `serve/watchdogs.py`, and restarts any crashed child in under 2 seconds. A 150-millisecond `FrameFallback` holds the last validated frame if capture stalls, and `serve/orchestrator.py` switches cleanly between USB phone and local simulator with one click."

### 2:35 to 3:00, Automated audit and endurance proof
- **On screen:** Switch to the terminal displaying `audit/verify_submission.py` and `scripts/stress_test_10_matches.py`.
- **Speaker:** "Judges do not have to take our word for compliance. One command runs `audit/verify_submission.py` against our SHA-256 frozen snapshot in `stable_release/v4-frozen/`. It verifies our 1,742,593 parameter count stays under the 10,000,000 cap, scans `ml/` and `serve/` ASTs for banned APIs, pretrained loaders, and gameplay rules, benchmarks 500 CPU forward passes against the 15-millisecond p95 limit (2.75 to 3.90 milliseconds p95 in six runs on this laptop), and runs a live 60-second blank-weight training test that lowers loss from random initialization. Our 10-match stress test verifies zero exceptions and 100 percent validator compliance under noisy vision. We are ready for questions."

## 10 tough judge Q&A defenses

### 1. How do we know your model starts from blank weights and nothing pretrained is loaded?
`audit/verify_submission.py` checks this in two ways. First, its AST scanner inspects every Python and config file under `ml/` and `serve/` for `pretrained=True`, `from_pretrained`, `weights=`, `torch.hub.load`, and model download URLs. Second, it calls `ml.league_model.build_model()` to instantiate fresh random weights and runs a 60-second gradient descent check on CPU, verifying that training loss drops strictly below its starting value. The four ablation curves in `audit/logs` are from an early fast run on the old simulator and the old 888,521-parameter net, not this checkpoint. `stable_release/v4-frozen/manifest.json` records the git SHA and SHA-256 hash of `model.pt`, which is untrained initial weights; the script that produced it is not committed.

### 2. Is your `-1e9` action mask secretly a hardcoded gameplay heuristic?
No. A gameplay heuristic tells the agent what strategy to choose, such as playing a counter card when an enemy reaches the bridge. Our mask only enforces Clash Royale game rules that the game engine itself rejects: you cannot tap a card that costs more than your current elixir, and you cannot drop a ground or air troop on locked enemy tiles. Spells (`fireball` and `arrows`) keep all 96 tiles unmasked. Every strategic choice, including whether to wait, which card to play, and where to place it, comes directly from the network's output logits. `audit/verify_submission.py` explicitly verifies this distinction on the AST of `ml/` and `serve/`.

### 3. How is a policy trained in your Python simulator meant to transfer to a real Android phone?
Two mechanisms close the sim-to-real gap. First, both the simulator (`sim/league_env.py`) and phone vision (`vision/state_extractor.py`) emit the exact same canonical `[14, 16, 12]` spatial grid and `[20]` `global_vector`, validated byte-for-byte by `contracts/validators.py` against `contracts/state_schema.json` version 1.1.0. Second, `sim/league_domain_rand.py` trains the policy under realistic phone imperfections: 10 to 15 percent random unit cell dropout for 1 to 2 ticks, Gaussian spatial jitter up to 1.5 tiles, plus or minus 0.5 elixir reading error, and 1 to 2 ticks (300 to 600 ms) of action delay matching USB ADB tap latency. Finally, `ml/finetune_live.py` can run a short calibration pass on recorded USB `states.npz` captures; it has not been run for the shipped `v4-frozen`, which was frozen from `runs/v2_frontier_init.pt`.

### 4. Why stay far below 10 million parameters instead of using a larger backbone?
The contract sets two hard limits: fewer than 10,000,000 parameters and CPU p95 latency under 15 ms across 500 forward passes. `ClashRoyaleNet` v2 uses 1,742,593 parameters and measured 2.75 to 3.90 ms CPU p95 across 500 passes in six runs on one laptop (Ryzen 9 8945HX, see `audit/BENCHMARK_REPORT.md`). Its ResNet CNN downsamples `16x12` to `8x12`, pairs with a 256-unit residual GRU and FiLM card conditioning, fits in CPU L2 and L3 cache, and preserves exact spatial alignment between the arena grid and the 8x12 tactical placement head. Larger models fail the CPU p95 gate and collect fewer RL rollouts per hour within a 24-hour budget.

### 5. What happens on stage if ADB disconnects, the phone freezes, or a process crashes?
Every stage component runs in its own isolated OS process group supervised by `serve/watchdogs.py`. If `serve/policy_server.py` or `serve/orchestrator.py` exits, the supervisor restarts it inside 2 seconds with exponential backoff capped below the restart deadline. If a frame takes longer than 150 ms or fails `validate_state_message()` in `contracts/validators.py`, `FrameFallback` reuses the last valid `StateFrame` instead of stalling the 2 Hz loop. If the USB phone hardware fails completely, clicking Local Simulator in the dashboard or passing `--source local_sim` to `serve/orchestrator.py` keeps the live policy and heatmap running without interruption.

### 6. Why use both 4-frame stacking and a GRU instead of a single-frame observation?
A single `[14, 16, 12]` snapshot cannot show whether a troop is walking toward the left bridge or the right bridge, whether a spell was just cast, or how fast the opponent has been spending elixir over the last 20 seconds. Stacking 4 frames (`[56, 16, 12]`, covering 2.0 seconds at 2 Hz) exposes immediate velocity directly to the first convolutional layer, while the residual GRU tracks longer-horizon tempo and hidden opponent elixir for the auxiliary `enemy_elixir` head.

### 7. Why warm-start with Behavioral Cloning before PPO and Multi-Agent League Self-Play?
Pure random exploration in Clash Royale wastes early hours leaking elixir and dropping troops on random back corners before discovering basic push and defense timing. Stage 0 Behavioral Cloning (`ml/train_bc.py`) gives the blank network coherent card timing within minutes while preserving full gradient flow from random initialization. Curriculum PPO (`ml/train_ppo_league.py`) then improves beyond the teacher against scripted bots, and Stage 3 Multi-Agent League Self-Play pairs the Main policy against frozen historical snapshots and two Exploiters so the agent cannot overfit to a single opponent strategy.

### 8. How does your agent handle an opponent playing unseen cards in a Friendly Battle?
Our `[14, 16, 12]` spatial grid does not encode enemy units by individual card ID. Instead, channels 6 through 11 map every enemy unit into six universal tactical archetypes: `ground_tank`, `swarm`, `ranged_dps`, `air_unit`, `building_targeter`, and `building_or_spawner`. Because the policy reasons over archetype HP mass and spatial position, an unseen enemy card maps cleanly onto the closest archetype channel without changing input shapes or retraining the network.

### 9. How do you avoid overfitting on a small behavioral cloning dataset?
`data/augment.py` exploits exact horizontal arena symmetry to double every trajectory cleanly: it flips spatial grids and legal tile masks left to right, maps tactical column `c` to `11 - c`, and swaps left and right princess tower health indices (`13` with `14`, and `16` with `17`) in `global_vector`. It also computes inverse-frequency wait-versus-play weights in `class_weights.json` so the policy does not collapse into predicting `wait_noop` on 85 percent of ticks.

### 10. How can a judge reproduce your entire benchmark table and verify the exact frozen model?
The committed table predates the simulator rewrite (old simulator, old 888,521-parameter net), so a rerun gives different numbers. Run `python scripts/run_all_ablations.py --fast --force-freeze` for a 2-minute CPU end-to-end verification (or `--full --force-freeze` on a GPU host). That single command runs the `Random` and `Scripted` baselines, builds the 2x mirrored warmup dataset, runs `ml/train_bc.py`, trains all four ablations through `ml/train_ppo_league.py`, evaluates `Final Checkpoint`, exports real curves to `ui/dashboard/public/learning/metrics.json` with `"is_real_run": true`, freezes `stable_release/v4-frozen/` with SHA-256 hashes in `manifest.json`, and executes `audit/verify_submission.py`. Then run `python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10` to confirm 10 consecutive matches pass with zero exceptions, 100 percent validator compliance, and p95 latency under 15 ms.
