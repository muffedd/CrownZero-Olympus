# Project status

This document tracks engineering completion across Slices 0 through 6 of `docs/AGENT_MASTER_SPEC.md`. It is kept on the `dev` branch.

## Summary by slice

| Slice | Scope | Code status | Verification command |
| --- | --- | --- | --- |
| Slice 0 | Frozen schema, validators, audit verifier | Complete | `pytest contracts/test_frame_validators.py` |
| Slice 1 | End-to-end serving loop, phone vision, ADB dry-run, dashboard | Complete | `pytest tests/test_cross_branch_integration.py` |
| Slice 2 | Simulator, scripted bots, 2x augmentation, BC warm-start, Curriculum PPO | Complete | `pytest sim/test_league_env.py data/test_augment.py` |
| Slice 3 | 4-frame ResNet + GRU + FiLM model, aux heads, domain rand, league self-play, 4 ablation configs | Complete | `python scripts/run_all_ablations.py --fast --force-freeze` |
| Slice 4 | Sim-to-real calibration script and immutable release freeze CLI | Code complete; run on live USB capture before freeze | `python ml/finetune_live.py --checkpoint ... --data ... --out ...` |
| Slice 5 | 10-match endurance and chaos verifier, judge audit script | Code complete; run against frozen checkpoint | `python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10` |
| Slice 6 | Stage pitch script, Q&A defense, backup laptop replication | Pitch and Q&A complete; hardware mirroring pending final freeze | `python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt --model ml/league_model.py --logs audit/logs` |

## Detailed slice checklist

### Slice 0: Contracts and infrastructure (Hours 0 to 2)
- `contracts/state_schema.json` (now v1.1.0; the league stack and `stable_release/v4-frozen/` were built against v1.0.0) freezes the `[14, 16, 12]` spatial grid, `[56, 16, 12]` 4-frame stack, `[20]` `global_vector`, 5-slot card head, 96-zone tactical head, auxiliary heads, and WebSocket runtime envelopes.
- `contracts/frame_validators.py` and `contracts/test_frame_validators.py` enforce shape, finiteness, range, binary mask, and elixir-cost legality checks with zero silent coercion.
- `audit/verify_submission.py` and `tests/test_verify_submission.py` enforce the 10,000,000 parameter ceiling, AST heuristic/API/pretrained scans, 500-pass CPU p95 budget (`< 15 ms`), 60-second blank-weight training check, and W&B report generation.

### Slice 1: End-to-end live loop (Hours 2 to 6)
- `vision/phone_capture.py`, `vision/state_extractor.py`, `vision/calibration.json`, and `vision/adb_executor.py` capture USB Android frames, extract canonical state tensors, and translate `[row, col]` actions to screen coordinates (dry-run by default).
- `serve/league_policy_server.py`, `serve/league_orchestrator.py`, and `serve/league_watchdogs.py` execute the 2 Hz decision loop with 4-frame ring buffering, 150 ms `FrameFallback`, sub-2-second child process restarts, and 1-click switching between `local_sim` and `usb_phone`.
- `ui/dashboard/` renders the live 8x12 heatmap, top 3 plays, win-probability bar, enemy elixir gauge, inference latency sparkline, and Proof of Learning tab.

### Slice 2: Simulator, data pipeline, and BC warm-start (Hours 6 to 11)
- `sim/league_env.py` implements `ClashRoyaleEnv` and `VectorizedClashEnv` with Level 11 tournament stats for the locked 8-card deck, bridge pathing, tower activation, double elixir, and sudden-death overtime.
- `sim/league_opponents.py` provides `RandomBot`, `PassiveBot`, `BridgeSpamBot`, and `HeavyBeatdownBot` for curriculum staging and reproducible benchmarks.
- `data/action_inferrer.py` extracts `(state, action)` pairs from 2 FPS match frames using elixir drop, hand swap, and deploy marker signals.
- `data/augment.py` applies exact 2x left-right arena mirror augmentation (memmap-safe for 8 GB RAM hosts) and emits `class_weights.json`.
- `ml/train_bc.py` runs Stage 0 behavioral cloning from blank random weights using `class_weights.json` and atomic `.pt` checkpoint writes.

### Slice 3: Full model, domain randomization, and league self-play (Hours 11 to 16)
- `ml/league_model.py` implements `ClashRoyaleNet` across three ablation variants (`sparse_mlp`, `spatial_cnn`, and `final` ResNet CNN + residual GRU + FiLM card-conditioned spatial head + auxiliary win probability and enemy elixir heads).
- `sim/league_domain_rand.py` injects 10 to 15 percent troop cell dropout, 0.75-tile Gaussian spatial jitter, plus or minus 0.5 elixir noise, and 1 to 2 step (300 to 600 ms) action lag.
- `ml/train_ppo_league.py` runs 3-stage Curriculum PPO (Passive, BridgeSpam and Beatdown, and Multi-Agent League Self-Play with Main against frozen snapshots and 2 Exploiters).
- `ml/configs/` contains YAML configs for BC (`ablation_bc_default.yaml`), reward sweeps, and all four tracked W&B ablations (`ablation_1_sparse_mlp.yaml`, `ablation_2_masked_cnn.yaml`, `ablation_3_domain_rand.yaml`, `ablation_4_league_final.yaml`).
- `scripts/run_all_ablations.py` orchestrates baselines, warmup dataset generation, 2x mirroring, BC warm-start, all four ablations, `Final Checkpoint` evaluation, dashboard `metrics.json` export with `"is_real_run": true`, release freeze, and `audit/verify_submission.py`.

### Slice 4: Sim-to-real calibration and hard freeze (Hours 16 to 18)
- `ml/finetune_live.py` calibrates a trained `.pt` checkpoint on real `states.npz` USB captures from `vision/state_extractor.py`.
- `scripts/freeze_release.py` writes an immutable snapshot under `stable_release/<tag>/` containing `model.pt`, `config.yaml`, `state_schema.json`, and `manifest.json` (git SHA, SHA-256 checksums, UTC timestamp, and parameter count), refusing overwrites without `--force`.
- `stable_release/v4-frozen/` currently holds untrained frontier-model initial weights (runs/v2_frontier_init.pt), 1,742,593 params, origin not yet confirmed. It is not a trained policy.
- Remaining live task: record 10 USB phone matches, run `ml/finetune_live.py`, and freeze `stable_release/v4-frozen/`.

### Slice 5: Endurance stress test and audit gate (Hours 18 to 22)
- `scripts/stress_test_10_matches.py` runs 10 consecutive full matches across all four scripted bots and `DomainRandomizationWrapper`, gating on zero exceptions, 100% `Validators` pass rate, zero illegal actions, and CPU p95 under 15 ms.
- Remaining live task: execute `scripts/run_all_ablations.py --full --force-freeze`, `scripts/stress_test_10_matches.py`, and `audit/verify_submission.py` in a PyTorch environment and commit the verified `audit/BENCHMARK_REPORT.md` and `ui/dashboard/public/learning/metrics.json`.

### Slice 6: Stage demo and submission pack (Hours 22 to 24)
- `docs/STAGE_PITCH_AND_QA.md` provides the timed 3-minute Arena Finals script and 10 technical Q&A defenses.
- Remaining live task: copy `stable_release/v4-frozen/` to both demo laptops, verify both USB phones, record a 60-second unedited backup match clip, and submit before Hour 23:15.
