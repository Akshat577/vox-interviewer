# VoxInterviewer — Real-Provider Voice Pipeline, Endpointing & Rubric Benchmark

- **Generated At:** `2026-12-17T16:26:16.238104+00:00`
- **Providers:** `faster_whisper (tiny.en) + piper + rule_based`
- **CI Quality Gate:** `PASSED`

## 1. Real Spoken-Audio End-to-End Latency (`n = 12` real WAV turns)

| Stage | p50 (ms) | p95 (ms) | Notes |
| :--- | ---: | ---: | :--- |
| Real STT (`faster-whisper`) | `323.1` | `413.6` | Mean WER: `0.163` |
| Interviewer LLM TTFT | `13.1` | `13.1` | Clause 1 arrival |
| Real Neural TTS TTFB (`piper-tts`) | `85.6` | `105.4` | First PCM16 audio chunk |
| **Total End-to-End TTFA** | **`422.7`** | **`527.6`** | STT + LLM Clause 1 + TTS Chunk 1 |

## 2. Adaptive Endpointing Before / After Premature Cut-Offs

| Endpointing Policy | Premature Cut-Offs (Hesitation Turns) | Complete-Turn Finalize Delay (p50) |
| :--- | ---: | ---: |
| Fixed Silence (`520 ms`) | `6/6` | `454.0 ms` |
| **Adaptive Semantic (`480 / 1150 ms`)** | **`0/6`** | **`406.3 ms`** |

## 3. Barge-In, Streaming Pipelining & Rubric Validation (`15` Human-Annotated Transcripts)

| Metric | Measured Value | Target |
| :--- | ---: | :--- |
| VAD Speech-Onset Detection | `40.0 ms` | `<= 60.0 ms` |
| Barge-In Async Task Cancel (p50 / p95) | `0.04 / 0.07 ms` | `<= 50.0 ms` |
| Clause-Streaming vs Non-Streaming TTFA | `92.4` vs `204.6 ms` (`2.21x`) | `>= 1.50x` |
| Rubric vs Human Gold (`MAE` / `±1pt` / `Pearson r`) | `0.467` / `0.920` / `0.955` | `r >= 0.850` |

## Quality Gate Checks

- PASS: VAD speech-onset latency = 40.0 ms <= 60.0 ms
- PASS: Barge-in async cancel p95 = 0.07 ms (8/8 trials) <= 50.0 ms
- PASS: Clause-streaming TTFA speedup = 2.21x (92.4ms vs 204.6ms)
- PASS: Rubric vs human gold: MAE=0.467, within-1pt=0.920 (69/75), Pearson r=0.955
- PASS: Adaptive endpointing premature cut-offs 6/6 -> 0/6 (complete-turn delay p50=406ms)
