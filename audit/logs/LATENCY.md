Latency note: p95 latency depends on machine load and torch thread count. The frozen ~8.02M-logged-step checkpoint (`stable_release/v4-frozen/model.pt`, sha256 `68ad8d64`) runs well under the 15.0 ms CPU p95 budget across 500 forward passes.

## Measured latency (2026-12-05)

Budget: CPU p95 under 15 ms across 500 forward passes (`contracts/state_schema.json`, `cpu_inference_p95_ms_budget`).

Command: `python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt` times 500 CPU forward passes at batch 1 after 10 warm-up passes on `stable_release/v4-frozen/model.pt` (sha256 `68ad8d64`, 1,742,593 parameters).
