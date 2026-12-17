"""Streaming Speech-to-Text (STT) providers: Deepgram Nova-3, Faster-Whisper, and Mock."""

from __future__ import annotations

import asyncio
import io
import json
import wave
from collections import deque
from typing import Protocol

import httpx
import numpy as np


class STTProvider(Protocol):
    """Protocol for PCM16 utterance transcription."""

    async def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str: ...


class DeepgramSTTProvider:
    """Deepgram Nova-2/3 low-latency linear16 transcription."""

    def __init__(self, api_key: str, model: str = "nova-3") -> None:
        self._api_key = api_key
        self._model = model

    async def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if not pcm_bytes:
            return ""
        url = (
            f"https://api.deepgram.com/v1/listen"
            f"?model={self._model}&encoding=linear16&sample_rate={sample_rate}&channels=1&smart_format=true"
        )
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                headers={
                    "Authorization": f"Token {self._api_key}",
                    "Content-Type": "application/octet-stream",
                },
                content=pcm_bytes,
            )
            resp.raise_for_status()
            data = resp.json()
        alternatives = (
            data.get("results", {}).get("channels", [{}])[0].get("alternatives", [{}])
        )
        return str(alternatives[0].get("transcript", "")).strip()

    async def open_live_stream(self, sample_rate: int = 16000):
        """Open a full-duplex Deepgram WebSocket stream for interim + final transcripts."""
        import websockets

        uri = (
            f"wss://api.deepgram.com/v1/listen"
            f"?model={self._model}&encoding=linear16&sample_rate={sample_rate}"
            f"&channels=1&interim_results=true&endpointing=300"
        )
        return await websockets.connect(
            uri,
            additional_headers={"Authorization": f"Token {self._api_key}"},
        )


class FasterWhisperSTTProvider:
    """Local offline Whisper transcription via faster-whisper."""

    def __init__(self, model_size: str = "base.en") -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")

    async def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if not pcm_bytes:
            return ""
        audio_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        def _run() -> str:
            segments, _ = self._model.transcribe(audio_f32, language="en", vad_filter=False)
            return " ".join(seg.text.strip() for seg in segments).strip()

        return await asyncio.to_thread(_run)


class MockSTTProvider:
    """Deterministic STT provider for offline demos, tests, and automated voice benchmarks."""

    def __init__(self, scripted_utterances: list[str] | None = None) -> None:
        self._queue: deque[str] = deque(scripted_utterances or [])
        self._default_turns = deque(
            [
                "Let's clarify functional requirements first: we need p95 query latency under 300ms and 10k QPS across a hybrid vector and BM25 index.",
                "At a high level, an API gateway routes requests to Redis semantic cache, Qdrant hybrid retrieval with RRF, and a cross-encoder reranker.",
                "To handle bottlenecks and failover, we shard Qdrant collections across availability zones with circuit breakers and Kafka async re-indexing.",
            ]
        )

    def push_scripted(self, text: str) -> None:
        """Queue an utterance string to be returned on next PCM speech endpoint."""
        self._queue.append(text)

    async def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        await asyncio.sleep(0.008)  # Simulate realistic non-blocking async hop
        if self._queue:
            return self._queue.popleft()
        if self._default_turns:
            turn = self._default_turns.popleft()
            self._default_turns.append(turn)
            return turn
        dur_s = len(pcm_bytes) / (sample_rate * 2)
        return f"Captured {dur_s:.1f}s candidate audio response."


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw PCM16 mono bytes in a RIFF/WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def build_stt_provider(
    provider: str,
    deepgram_api_key: str | None = None,
    deepgram_model: str = "nova-3",
    whisper_model_size: str = "tiny.en",
) -> STTProvider:
    """Instantiate configured STT provider."""
    if provider == "deepgram":
        if not deepgram_api_key:
            raise ValueError("DEEPGRAM_API_KEY is required when STT_PROVIDER=deepgram")
        return DeepgramSTTProvider(api_key=deepgram_api_key, model=deepgram_model)
    if provider == "faster_whisper":
        return FasterWhisperSTTProvider(model_size=whisper_model_size)
    return MockSTTProvider()


def parse_deepgram_ws_message(raw_msg: str) -> tuple[str, bool]:
    """Extract (transcript, is_final) from a Deepgram WebSocket JSON frame."""
    payload = json.loads(raw_msg)
    alt = payload.get("channel", {}).get("alternatives", [{}])[0]
    return str(alt.get("transcript", "")).strip(), bool(payload.get("is_final", False))
