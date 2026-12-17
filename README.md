# VoxInterviewer

**Real-Time AI System-Design & Technical Mock Interviewer (Streaming VAD, STT, Clause-Chunked LLM, Streaming TTS & Barge-In Cancellation)**

VoxInterviewer is a low-latency, full-duplex AI voice agent engineered for realistic system-design and AI-architecture mock interviews. Instead of slow turn-based *"record WAV -> Whisper -> GPT -> play audio"* loops, it streams `20 ms` PCM16 audio frames bidirectionally over WebSockets (with an optional LiveKit WebRTC SFU worker), cancels in-flight TTS immediately on mid-sentence barge-ins, and updates a live **Mermaid Architecture Whiteboard** and **5-Axis Rubric Scorecard** in real time via tool execution.

---

## Architecture

```mermaid
sequenceDiagram
    participant Mic as Browser Mic / LiveKit WebRTC
    participant VAD as StreamingVAD (20ms PCM16)
    participant STT as Streaming STT (Deepgram Nova-3 / Whisper / Mock)
    participant LLM as Clause-Chunked LLM (Gemini / OpenAI / Groq)
    participant Tools as Rubric & Mermaid Board Tools (SQLite)
    participant TTS as Streaming TTS (Cartesia Sonic / ElevenLabs)

    Mic->>VAD: 20ms PCM16 audio frames (16kHz)
    alt User interrupts while Agent SPEAKING (>180ms speech)
        VAD-->>LLM: Cancel asyncio speaking task immediately
        VAD-->>Mic: Emit {type: "interrupt"} -> flush audio jitter buffer
    end
    VAD->>STT: Speech endpoint -> utterance PCM
    STT->>LLM: Final transcript
    par Live Tool Updates
        LLM->>Tools: Extract components -> Mermaid graph + 5-axis rubric -> SQLite
    and Sentence-Boundary Pipelining
        LLM->>TTS: Flush Clause 1 while generating Clause 2..N
        TTS-->>Mic: Stream PCM16 audio chunks + latency telemetry
    end
```

---

## Measured Voice Pipeline Benchmarks

Executed via `vox evaluate --gate` ([benchmark.py](src/vox_interviewer/eval/benchmark.py), [voice_benchmark.md](reports/voice_benchmark.md)):

| Metric | Measured | Target |
| :--- | ---: | :--- |
| **VAD Speech-Onset Detection** | `40.0 ms` | `<= 60.0 ms` |
| **Barge-In Task Cancellation (8/8 trials)** | `0.04 ms` p50 / `0.06 ms` p95 | `<= 50.0 ms` |
| **Non-Streaming Buffering TTFA** | `204.6 ms` | Baseline |
| **Clause-Streaming TTFA** | `91.4 ms` (**`2.24x` faster**) | `>= 1.50x` |
| **Rubric & Architecture Tool Accuracy** | `1.000` | `>= 0.850` |

---

## Key Engineering Highlights
* **Frame-Level Streaming VAD & Hysteresis (`src/vox_interviewer/audio/vad.py`):** Processes `20 ms` PCM16 frames (`16 kHz`), rejects single-frame clicks (`< 40 ms`), preserves `60 ms` pre-roll audio, and enforces a `180 ms` sustained-speech barge-in window (`VAD_BARGE_IN_MS`) to avoid false interruptions.
* **Async Barge-In & Client Jitter-Buffer Flush (`src/vox_interviewer/pipeline/orchestrator.py`):** Cancels the active LLM + TTS `asyncio.Task` in `< 0.1 ms`, truncates the assistant's transcript at the exact spoken character offset, and emits `{type: "interrupt"}` so the browser stops queued WebAudio playback instantaneously.
* **Pluggable Cloud & Offline Providers:**
  * **STT:** `deepgram` (Nova-3 WebSocket/REST), `faster_whisper` (local CPU), or `mock` (offline deterministic).
  * **TTS:** `cartesia` (Sonic raw `pcm_s16le`), `elevenlabs` (Flash PCM), `openai`, or `mock` (PCM cadence + browser speech synthesis).
  * **LLM:** `gemini` (SSE stream), `openai`, `groq`, or `rule_based` (offline scenario-aware interviewer).
  * **WebRTC SFU:** Optional `livekit-agents` worker (`vox livekit-worker`) + HS256 JWT token endpoint (`POST /api/livekit/token`).
* **Live Architecture Whiteboard & Rubric Telemetry:** Detects system components verbally (`API Gateway`, `Redis`, `Qdrant`, `BM25`, `Cross-Encoder`, `Kafka`, `Circuit Breaker`, etc.) and updates a live Mermaid diagram + 5-axis rubric in SQLite (`src/vox_interviewer/storage/sqlite_store.py`) alongside per-turn `STT ms`, `LLM TTFT`, `TTS TTFB`, `E2E TTFA`, `WPM`, and filler-word counts.

---

## Quickstart

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env

# Run unit, VAD, barge-in & WebSocket tests
pytest -v

# Run automated voice pipeline latency & barge-in benchmark
vox evaluate --gate

# Launch Live Voice Studio UI & WebSocket server
vox serve --host 127.0.0.1 --port 8010
# Open http://127.0.0.1:8010
```

*(To enable live cloud voice models, set `STT_PROVIDER=deepgram`, `TTS_PROVIDER=cartesia`, `LLM_PROVIDER=gemini` (or `openai`/`groq`) with your API keys in `.env`.)*
