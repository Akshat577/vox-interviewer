"""Configuration settings for VoxInterviewer."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VoxInterviewer"
    app_env: str = "development"
    db_path: str = "./data/vox_interviewer.db"
    reports_dir: str = "./reports"

    # Audio & VAD parameters
    sample_rate: int = 16000
    frame_duration_ms: int = 20
    vad_speech_rms_threshold: float = Field(default=0.018, ge=0.001, le=0.5)
    vad_barge_in_ms: int = Field(default=180, ge=40, le=1000)
    vad_endpoint_silence_ms: int = Field(default=520, ge=150, le=3000)
    adaptive_endpointing: bool = True
    vad_soft_endpoint_ms: int = Field(default=480, ge=150, le=1500)
    vad_hard_endpoint_ms: int = Field(default=1150, ge=500, le=4000)

    # STT configuration
    stt_provider: Literal["mock", "deepgram", "faster_whisper"] = "mock"
    deepgram_api_key: str | None = None
    deepgram_model: str = "nova-3"
    whisper_model_size: str = "tiny.en"

    # TTS configuration
    tts_provider: Literal["mock", "piper", "cartesia", "elevenlabs", "openai"] = "mock"
    piper_voice_path: str = "./data/voices/en_US-amy-low.onnx"
    cartesia_api_key: str | None = None
    cartesia_voice_id: str = "a0e99841-438c-4a64-b679-ae501e7d6091"
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"

    # LLM configuration
    llm_provider: Literal["rule_based", "gemini", "openai", "groq"] = "rule_based"
    llm_model: str = "gemini-2.5-flash"
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    groq_api_key: str | None = None

    # LiveKit WebRTC optional configuration
    livekit_url: str | None = None
    livekit_api_key: str | None = None
    livekit_api_secret: str | None = None

    def ensure_dirs(self) -> None:
        """Create required directories if missing."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.reports_dir).mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return initialized Settings."""
    s = Settings()
    s.ensure_dirs()
    return s
