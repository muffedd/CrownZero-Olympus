# CrownZero judge pitch and hard Q&A

Team Olympus, Clash of Commits, PS-AI-02

## The 90-second pitch

CrownZero is a small neural network that plays Clash Royale on a real Android phone in real time, trained from blank random weights inside this hackathon.

Most game bots either call an external cloud AI or follow hand-written if-then rules. We banned both. Our model has 1,742,593 parameters, under one-fifth of the 10 million cap, runs on a laptop CPU in 5 milliseconds per decision, and makes two decisions every second.

Here is how the loop works on a real phone:

1. **See.** The phone streams its screen over USB. Our vision code reads elixir, cards in hand, match time, tower health, and troops on the board.
2. **Decide.** Our neural network looks at the last four frames and picks a card slot and a spot on the 8 by 12 arena grid. A legality mask blocks impossible moves such as playing a card you cannot afford, and nothing else is hard-coded.
3. **Act.** A persistent USB shell taps the card and the arena tile on the phone in under 0.1 seconds.
4. **Verify.** A live browser dashboard displays the board, the model's placement heatmap, its win estimate, and its latency, while an automated audit script checks our code for banned APIs, parameter limits, speed, and blank-weight learning.

To train fast without paying for huge cloud clusters, we built a custom multi-threaded Rust simulator that runs 64 games at once across 12 CPU cores. Starting from blank random weights, our model climbed from 0.0% to 87.5% win rate against our Stage 2 simulator bots across 7.93 million training steps, cutting training loss by more than 43%.

## Why we chose this architecture and methodology

### Why this architecture (`ClashRoyaleNet` v2, 1.74M parameters)

Clash Royale is a spatial, real-time card game with two linked decisions every half-second: which card to play (or wait), and where on the 8 by 12 arena to drop it. A plain flat neural network forgets where units sit relative to the bridges and towers, while a giant vision transformer is too slow for a laptop CPU.

We designed a compact two-branch network around four practical constraints:

1. **Spatial branch with map awareness.** The board enters as a 16 by 12 grid stacked across the last 4 frames so the model sees troop movement direction and speed. We attach coordinate channels (CoordConv) so every layer knows exact distance to the river and bridges, then compress it to the 8 by 12 placement grid using lightweight residual blocks with global pooling (KataGo style) so a troop in the left lane can influence a defense in the right lane.
2. **Weight-shared reasoning loop.** Instead of stacking many heavy layers that blow the parameter and latency budgets, the spatial core loops three times using the same weights. That gives deeper tactical reasoning inside 1,742,593 parameters and 4.99 ms CPU latency.
3. **Global branch for non-board facts.** Elixir, match timer, tower health, and the 4 cards in hand go through a small embedding and residual MLP (SimBa style to keep training stable), then fuse into the spatial map via FiLM modulation.
4. **Factored card-then-zone head with legality masking.** The model picks the card first, then conditions its 8 by 12 placement map on that chosen card using FiLM plus a cross-attention pointer (AlphaStar style). A legality mask sets unaffordable cards and illegal enemy-half troop tiles to minus infinity before sampling, enforcing game rules with zero hand-coded strategy.

### The engineering methodology that led us here

We treated this as a closed-loop robotics problem rather than an offline notebook experiment:

1. **Contract-first isolation.** We froze a single JSON state and action schema (`contracts/state_schema.json` v1.1.0) so the phone vision pipeline, the simulator, the trainer, the serving loop, and the dashboard can all be swapped or tested independently without breaking each other.
2. **Fast simulation first, real phone second.** Real phone matches run at 2 decisions per second, which is far too slow for reinforcement learning. We built a Python simulator first for correctness, then ported the inner physics loop to C and Rust (`sim/rust_vec_env.rs`) to run 64 matches in parallel across 12 CPU cores.
3. **Curriculum and ablations over guesswork.** We moved step by step: blank-weight smoke test, behavioral cloning warm-start, Stage 1 passive bot, Stage 2 aggressive and heavy bots (lifting win rate from 0.0% to 87.5% across 7.93M steps), and then Stage 3 multi-agent league self-play with exploiter bots.
4. **Measure real-phone bottlenecks before tuning.** Testing on a physical phone exposed three real-world failures that never showed up in the simulator: a 10.5-second ffmpeg startup stall (fixed to 0.4 s), 226 ms tap overhead (fixed to 0.04 ms host wait with a persistent ADB shell), and a sim-to-real vision gap where phone troop detection missed roughly half of enemy units. We addressed that gap by adding 50% horizontal lane mirroring and phone-matched troop dropout directly into the Rust training loop, followed by live-frame ResFiT calibration.

## Live demo flow

1. Show the live dashboard at `http://127.0.0.1:8080` running the frozen model (`stable_release/v4-frozen/model.pt`).
2. Flip the top-right toggle between **Local Simulator** and **Live USB Phone** to show the exact same model driving both.
3. Open **Proof of learning** to show the real logged training curves, then show a recorded real-phone match clip from `runs/demo_matches/`.
4. Mention that `python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt` exits 0 with 1,742,593 parameters, 4.99 ms CPU p95 latency, and 0 banned imports.

## Hard questions industry judges will ask

### 1. Why does your model win 87.5% in the simulator but still lose matches on the real phone?

This is the classic sim-to-real gap, the same problem robotics teams face when moving a policy from a simulator to a physical robot.

Two specific gaps caused the phone losses. First, our phone camera parser currently detects about half of the enemy troops on a live screen, while our fast Rust simulator originally showed 100% of troops with zero noise. Second, the phone account sits at over 5,000 trophies against human players and level 12 to 13 bots, whereas our 7.93M-step model trained mainly against fixed scripted simulator bots and fell into a habit of pushing one lane.

We proved this directly: adding 50% horizontal lane mirroring and phone-level troop dropout to the Rust simulator immediately exposed the habit, and we then ran multi-agent self-play and live-frame calibration on real phone recordings to close that gap.

### 2. How do we know you did not secretly call an LLM or use a pretrained model?

You do not have to take our word for it. We built an automated audit script (`audit/verify_submission.py`) and a unit test (`tests/test_no_forbidden.py`) that scan the codebase for AI vendor libraries, API URLs, and pretrained weight loaders. The audit also initializes a brand-new blank copy of our network and trains it for 60 seconds from scratch, verifying that loss drops from 43.35 to 0.000015. Every released checkpoint is locked with a SHA-256 hash in `stable_release/v4-frozen/manifest.json`.

### 3. You say there are no hand-coded gameplay rules. What about the legality mask?

The legality mask only enforces the rules of the game, never strategy. In chess terms, it tells the AI that a rook moves in straight lines and that you cannot play a 5-elixir Giant when you only have 3 elixir. It never tells the AI which card is good, when to defend, or where to place a troop. Every tactical choice comes from the neural network weights.

### 4. Why build your own Rust simulator instead of training directly on the phone?

A real Clash Royale match takes 3 minutes for about 360 decisions. Training for 7.93 million decisions on one phone would take over 12 years of nonstop play. Our multi-threaded Rust simulator runs 64 matches in parallel on a single laptop CPU, letting us run millions of decisions in a few hours. We then bridge back to the real phone with vision noise randomization and live-frame calibration.

### 5. What happens if the USB cable is bumped, a frame drops, or the policy server crashes mid-match?

We built the serving loop like a real production system. A frame watchdog reuses the last valid frame if capture stalls, and our dispatcher refuses to tap on stale frames so the bot never double-spends elixir on an old picture. Process watchdogs restart the orchestrator or policy server in about 1.5 seconds if either crashes, and the dashboard toggle lets an operator switch from the live phone to the simulator with one click.

### 6. Why did you pick a 1.74 million parameter model when the cap is 10 million?

Speed and training throughput on real hardware. A 10 million parameter model would run slower on CPU and take far more steps to train inside a hackathon window. Our 1.74 million parameter network uses coordinate channels so it knows where the river and bridges are, shares weights across three reasoning loops to save parameters, and runs in 4.99 ms on CPU, three times faster than the 15 ms budget.

### 7. What was the hardest engineering bug you hit on the live phone?

Two bugs crippled the real phone loop until we measured them end to end. First, a video decoder flag (`-fflags nobuffer`) made ffmpeg drop the first keyframe from Android `screenrecord`, causing a 10.5-second freeze at startup and every 3 minutes. Removing that flag cut startup from 10.5 seconds to 0.4 seconds. Second, running two separate `adb shell input tap` commands per play added 226 ms of Windows process overhead. Replacing them with one persistent `adb shell` pipe dropped host wait time to 0.04 ms.

### 8. If you had one more week, what would make the agent beat top human players?

Three concrete upgrades. First, train a dedicated lightweight object detector on labelled Clash Royale frames so troop recall rises from roughly 50% to above 95% on the real phone. Second, run 50 million or more steps of Stage 3 multi-agent league self-play on a cloud A100 GPU so adaptive exploiter bots eliminate every weak habit. Third, train on diverse decks and card levels so the policy generalizes beyond the locked 8-card deck.
