"""Optional LiveKit WebRTC SFU Worker & Room Access Token Generator."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from vox_interviewer.config import Settings, get_settings


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def create_livekit_token(
    api_key: str,
    api_secret: str,
    room_name: str,
    identity: str,
    ttl_seconds: int = 3600,
) -> str:
    """Generate a LiveKit-compatible HS256 JWT without extra runtime dependencies."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": api_key,
        "sub": identity,
        "nbf": now,
        "exp": now + ttl_seconds,
        "video": {
            "roomJoin": True,
            "room": room_name,
            "canPublish": True,
            "canSubscribe": True,
            "canPublishData": True,
        },
    }
    signing_input = (
        f"{_b64url(json.dumps(header, separators=(',', ':')).encode())}."
        f"{_b64url(json.dumps(payload, separators=(',', ':')).encode())}"
    )
    sig = hmac.new(api_secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url(sig)}"


def run_livekit_worker(settings: Settings | None = None) -> None:
    """Start a LiveKit Agents WebRTC voice worker using Silero VAD, Deepgram, and Cartesia."""
    cfg = settings or get_settings()
    try:
        from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli
        from livekit.agents.voice import Agent, AgentSession
        from livekit.plugins import cartesia, deepgram, openai, silero
    except ImportError as exc:
        raise RuntimeError(
            "Install optional LiveKit extras first: uv pip install -e '.[livekit]'"
        ) from exc

    async def entrypoint(ctx: JobContext) -> None:
        await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
        session = AgentSession(
            vad=silero.VAD.load(),
            stt=deepgram.STT(model=cfg.deepgram_model, api_key=cfg.deepgram_api_key),
            llm=openai.LLM(model="gpt-4o-mini", api_key=cfg.openai_api_key),
            tts=cartesia.TTS(voice=cfg.cartesia_voice_id, api_key=cfg.cartesia_api_key),
            allow_interruptions=True,
            min_interruption_duration=cfg.vad_barge_in_ms / 1000.0,
        )
        agent = Agent(
            instructions=(
                "You are a Staff System-Design Interviewer. Keep spoken responses concise (2-3 sentences), "
                "probe scalability, failure modes, and concrete latency/QPS trade-offs."
            )
        )
        await session.start(agent=agent, room=ctx.room)
        await session.say("Welcome to the system design interview. Let's clarify requirements first.")

    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
