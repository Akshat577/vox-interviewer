"""Streaming Text-to-Speech (TTS) providers: Cartesia Sonic, ElevenLabs, OpenAI, and Mock."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol

import httpx

from vox_interviewer.audio.vad import synthesize_pcm16_tone


class TTSProvider(Protocol):
    """Protocol for streaming 16kHz PCM16 audio synthesis."""

    def synthesize_stream(self, text: str, sample_rate: int = 16000) -> AsyncIterator[bytes]: ...


class CartesiaStreamingTTS:
    """Cartesia Sonic ultra-low-latency streaming raw PCM16 TTS."""

    def __init__(self, api_key: str, voice_id: str) -> None:
        self._api_key = api_key
        self._voice_id = voice_id

    async def synthesize_stream(self, text: str, sample_rate: int = 16000) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        async with httpx.AsyncClient(timeout=30.0) as client, client.stream(
            "POST",
            "https://api.cartesia.ai/tts/bytes",
            headers={
                "X-API-Key": self._api_key,
                "Cartesia-Version": "2024-11-13",
                "Content-Type": "application/json",
            },
            json={
                "model_id": "sonic-2",
                "transcript": text,
                "voice": {"mode": "id", "id": self._voice_id},
                "output_format": {
                    "container": "raw",
                    "encoding": "pcm_s16le",
                    "sample_rate": sample_rate,
                },
            },
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size=1280):
                if chunk:
                    yield chunk


class ElevenLabsStreamingTTS:
    """ElevenLabs streaming PCM16 TTS."""

    def __init__(self, api_key: str, voice_id: str) -> None:
        self._api_key = api_key
        self._voice_id = voice_id

    async def synthesize_stream(self, text: str, sample_rate: int = 16000) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/{self._voice_id}/stream"
            f"?output_format=pcm_{sample_rate}"
        )
        async with httpx.AsyncClient(timeout=30.0) as client, client.stream(
            "POST",
            url,
            headers={"xi-api-key": self._api_key, "Content-Type": "application/json"},
            json={"text": text, "model_id": "eleven_flash_v2_5"},
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size=1280):
                if chunk:
                    yield chunk


class OpenAIStreamingTTS:
    """OpenAI audio/speech streaming PCM provider."""

    def __init__(self, api_key: str, voice: str = "alloy") -> None:
        self._api_key = api_key
        self._voice = voice

    async def synthesize_stream(self, text: str, sample_rate: int = 16000) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        async with httpx.AsyncClient(timeout=30.0) as client, client.stream(
            "POST",
            "https://api.openai.com/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini-tts",
                "input": text,
                "voice": self._voice,
                "response_format": "pcm",
            },
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size=1280):
                if chunk:
                    yield chunk


class PiperStreamingTTS:
    """Local ONNX neural TTS via piper-tts streaming 16kHz PCM16 audio chunks."""

    def __init__(
        self,
        voice_path: str = "./data/voices/en_US-amy-low.onnx",
        chunk_bytes: int = 1280,
    ) -> None:
        from piper_tts import PiperVoice

        vpath = Path(voice_path)
        if not vpath.exists():
            vpath.parent.mkdir(parents=True, exist_ok=True)
            from piper_tts.download_voices import download_voice

            download_voice(vpath.stem, vpath.parent)

        self._voice = PiperVoice.load(str(vpath))
        self._chunk_bytes = chunk_bytes

    async def synthesize_stream(self, text: str, sample_rate: int = 16000) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        chunks = await asyncio.to_thread(lambda: list(self._voice.synthesize(text)))
        for audio_chunk in chunks:
            pcm = audio_chunk.audio_int16_bytes
            for i in range(0, len(pcm), self._chunk_bytes):
                yield pcm[i : i + self._chunk_bytes]
                await asyncio.sleep(0)


class MockStreamingTTS:
    """Real-time chunked PCM16 synthesizer for offline playback & barge-in testing."""

    def __init__(self, chunk_ms: int = 40, pacing_delay_s: float = 0.015) -> None:
        self.chunk_ms = chunk_ms
        self.pacing_delay_s = pacing_delay_s

    async def synthesize_stream(self, text: str, sample_rate: int = 16000) -> AsyncIterator[bytes]:
        words = max(1, len(text.split()))
        # ~320ms per word capped to avoid overly long mock playback
        total_ms = min(4800, max(240, words * 180))
        num_chunks = max(1, total_ms // self.chunk_ms)
        for idx in range(num_chunks):
            freq = 195.0 + (idx % 5) * 18.0
            yield synthesize_pcm16_tone(
                duration_ms=self.chunk_ms,
                sample_rate=sample_rate,
                freq_hz=freq,
                amplitude=0.12,
            )
            await asyncio.sleep(self.pacing_delay_s)


def build_tts_provider(
    provider: str,
    piper_voice_path: str = "./data/voices/en_US-amy-low.onnx",
    cartesia_api_key: str | None = None,
    cartesia_voice_id: str = "",
    elevenlabs_api_key: str | None = None,
    elevenlabs_voice_id: str = "",
    openai_api_key: str | None = None,
) -> TTSProvider:
    """Instantiate configured streaming TTS provider."""
    if provider == "piper":
        return PiperStreamingTTS(voice_path=piper_voice_path)
    if provider == "cartesia":
        if not cartesia_api_key:
            raise ValueError("CARTESIA_API_KEY is required when TTS_PROVIDER=cartesia")
        return CartesiaStreamingTTS(api_key=cartesia_api_key, voice_id=cartesia_voice_id)
    if provider == "elevenlabs":
        if not elevenlabs_api_key:
            raise ValueError("ELEVENLABS_API_KEY is required when TTS_PROVIDER=elevenlabs")
        return ElevenLabsStreamingTTS(api_key=elevenlabs_api_key, voice_id=elevenlabs_voice_id)
    if provider == "openai":
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when TTS_PROVIDER=openai")
        return OpenAIStreamingTTS(api_key=openai_api_key)
    return MockStreamingTTS()
