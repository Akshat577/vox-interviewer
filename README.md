# VoxInterviewer

**Real-Time AI System-Design & Technical Mock Interviewer (Adaptive Semantic Endpointing, Real Streaming STT/TTS, Barge-In Cancellation & Validated Rubric)**

VoxInterviewer is a low-latency, full-duplex AI voice agent engineered for system-design and AI-architecture mock interviews. It streams `20 ms` PCM16 audio frames bidirectionally over WebSockets (with an optional LiveKit WebRTC SFU worker), prevents premature mid-thought cut-offs using **two-tier adaptive semantic endpointing**, cancels in-flight TTS immediately on mid-sentence barge-ins, and updates a live **Mermaid Architecture Whiteboard** and **5-Axis Rubric Scorecard** in SQLite.

---

## Architecture

```mermaid
sequenceDiagram
    participant Mic as Browser Mic / LiveKit WebRTC
    participant VAD as Adaptive StreamingVAD (20ms PCM16)
    participant STT as Real STT (faster-whisper / Deepgram Nova-3)
    participant LLM as Clause-Chunked LLM (Gemini / OpenAI / Groq / Local)
    participant Tools as Rubric & Mermaid Board Tools (SQLite)
    participant TTS as Real Neural TTS (Piper ONNX / Cartesia / ElevenLabs)

    Mic->>VAD: 20ms PCM16 audio frames (16kHz)
    alt User interrupts while Agent SPEAKING (>180ms speech)
        VAD-->>LLM: Cancel asyncio speaking task (<0.1ms)
        VAD-->>Mic: Emit {type: "interrupt"} -> flush audio jitter buffer
    end
    VAD->>STT: Soft Endpoint (480ms silence) -> partial check
    alt Dangling clause / hesitation ("and", "using", "should")
        VAD-->>Mic: Extend patience up to 1150ms (avoid cut-off)
    else Complete syntactic thought
        STT->>LLM: Finalized utterance
        par Live Tool Updates
            LLM->>Tools: Extract components -> Mermaid graph + 5-axis rubric -> SQLite
        and Sentence-Boundary Pipelining
            LLM->>TTS: Stream Clause 1 while generating Clause 2..N
            TTS-->>Mic: Stream PCM16 audio chunks + latency telemetry
        end
    end
```

---

## Measured Benchmarks (Real Speech Providers + Human Gold Set)

Executed via `vox evaluate --gate` ([benchmark.py](src/vox_interviewer/eval/benchmark.py), [voice_benchmark.md](reports/voice_benchmark.md)) across **12 real spoken-English `16 kHz` WAV fixtures** (`data/eval/audio/`) using **`faster-whisper (tiny.en)` + `piper-tts (en_US-amy-low)` + `rule_based`** on CPU *(swap in `DEEPGRAM_API_KEY` / `CARTESIA_API_KEY` / `GEMINI_API_KEY` in `.env` to benchmark cloud providers with the exact same harness)*:

### 1. Real Spoken-Audio End-to-End Latency (`n = 12` WAV turns)

| Pipeline Stage | p50 (ms) | p95 (ms) | Notes |
| :--- | ---: | ---: | :--- |
| **Real STT** (`faster-whisper tiny.en`) | `323.1` | `413.6` | Mean WER across 12 technical turns: `0.163` |
| **Interviewer LLM TTFT** (Clause 1) | `13.1` | `13.1` | Local `rule_based` clause-streamed baseline |
| **Real Neural TTS TTFB** (`piper-tts` ONNX) | `85.6` | `105.4` | First `16 kHz` PCM16 audio chunk emitted |
| **Total End-to-End TTFA** | **`422.7`** | **`527.6`** | Real STT + Clause 1 + First Neural Audio |

### 2. Adaptive Endpointing Before / After Premature Cut-Offs

Tested on **6 hesitation utterances** containing `680–750 ms` mid-thought pauses after open clauses (e.g., *"We need ten thousand queries per second and..."*) + **6 complete fast-turn utterances**:

| Endpointing Policy | Premature Cut-Offs (Hesitation Turns) | Complete-Turn Finalize Delay (p50) |
| :--- | ---: | ---: |
| Fixed Silence (`520 ms`) | `6/6` (100% cut off mid-thought) | `454.0 ms` |
| **Adaptive Semantic (`480 / 1150 ms`)** | **`0/6`** (zero premature cut-offs) | **`406.3 ms`** |

### 3. Rubric Validation Against Human Scoring (`15` Transcripts / `75` Ratings)
Evaluated against 15 human-annotated weak/mid/strong transcripts ([rubric_gold_set.json](data/eval/rubric_gold_set.json)):
* **Mean Absolute Error (MAE):** `0.467` (on 1–5 scale)
* **Within-1-Point Agreement (`±1 pt`):** `0.920` (`69/75` dimension scores)
* **Total-Score Pearson Correlation (`r`):** `0.955`

### 4. Barge-In Cancellation & Clause Pipelining
* **VAD Speech-Onset Detection:** `40.0 ms` (`2` consecutive `20 ms` frames)
* **Barge-In Async Task Cancel (8/8 trials):** `0.04 ms` p50 / `0.07 ms` p95
* **Clause-Streaming vs Non-Streaming TTFA:** `92.4 ms` vs `204.6 ms` (**`2.21x` speedup**)

---

## Quickstart

```bash
uv venv --python 3.12
source .venv/bin/activate
# Core + local neural STT/TTS (faster-whisper + piper-tts)
uv pip install -e ".[dev,local-speech]"
cp .env.example .env

# Run unit, adaptive VAD, barge-in & WebSocket tests
pytest -v

# Run full real-provider latency, adaptive endpointing & rubric validation gate
vox evaluate --gate

# Launch Live Voice Studio UI & WebSocket server
vox serve --host 127.0.0.1 --port 8010
# Open http://127.0.0.1:8010
```
