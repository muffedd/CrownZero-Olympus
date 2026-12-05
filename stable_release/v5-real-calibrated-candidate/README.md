# v5 real-calibrated candidate (NOT promoted)

Fine-tuned from `stable_release/v4-frozen/model.pt` with `ml/finetune_live.py` (self-distillation calibration, 8 epochs)
on 5,869 real in-match states re-extracted from 28 recorded live-phone matches (`scripts/videos_to_states.py`,
data in `data/live_capture/real_matches_20261205/`). Loss 0.156 -> 0.124.

- Real frames vs v4: card top-1 agreement 99.1%, zone top-1 agreement 91.8%, mean |win-prob shift| 0.40 (`drift.json`).
- Sim stress test, 10 matches: v4 4W/3D/3L, this 5W/2D/3L; 0 illegal actions, 0 exceptions, 0 validator failures.
  Both "passed: false" only on the 15 ms p95 latency budget (CPU shared with background training).
- Not yet tested on real matches. Improvement is unproven: keep v4-frozen as the release model.
