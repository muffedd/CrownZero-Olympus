# Benchmark report

| Run | win_rate | mean_return | episodes |
| --- | --- | --- | --- |
| Random | 0.1250 | -8.4363 | 4 |
| Scripted | 0.2500 | -4.0900 | 4 |
| Ablation 1 | 0.5000 | -0.2088 | 2 |
| Ablation 2 | 0.5000 | -1.2441 | 2 |
| Ablation 3 | 0.0000 | -16.9638 | 2 |
| Ablation 4 | 0.0000 | -16.2281 | 2 |
| Final Checkpoint | 0.3333 | -4.5374 | 6 |

Note: these win rates are from an earlier quick run on the old simulator.

Source: audit/logs

## This run

| Check | Value |
| --- | --- |
| parameter_count | 1742593 |
| p95_latency_ms | 16.429099952802062 |
| smoke_loss_start | 43.353939056396484 |
| smoke_loss_end | 0.001334457891061902 |

Note: p95_latency_ms depends on the machine and the torch thread count. The 16.43 ms above is over the 15 ms budget. An earlier README figure of 7.95 ms has no recorded machine or log. Re-measure on the demo laptop and record the CPU and thread count before quoting a number.
