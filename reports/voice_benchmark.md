# VoxInterviewer — Voice Pipeline Latency & Barge-In Benchmark

- **Generated At:** `2026-12-17T15:45:13.644649+00:00`
- **CI Quality Gate:** `PASSED`

| Metric | Measured Value | Target |
| :--- | ---: | :--- |
| VAD Speech-Onset Detection | `40.0 ms` | `<= 60.0 ms` |
| Barge-In Task Cancel (p50 / p95) | `0.04 / 0.06 ms` | `<= 50.0 ms` |
| Non-Streaming Buffering TTFA | `204.6 ms` | Baseline |
| Clause-Streaming TTFA | `92.4 ms` (`2.21x` faster) | `>= 1.50x` |
| Rubric & Architecture Tool Accuracy | `1.000` | `>= 0.850` |

## Quality Gate Checks

- PASS: VAD speech-onset latency = 40.0 ms <= 60.0 ms
- PASS: Barge-in async cancel p95 = 0.06 ms (8/8 trials) <= 50.0 ms
- PASS: Clause-streaming TTFA speedup = 2.21x (92.4ms vs 204.6ms)
- PASS: Rubric & Architecture tool accuracy = 1.000 >= 0.850
