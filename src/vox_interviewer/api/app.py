"""FastAPI WebSocket & REST backend for VoxInterviewer."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from vox_interviewer.agent.interviewer import InterviewerAgent
from vox_interviewer.agent.scenarios import PERSONAS, SCENARIOS
from vox_interviewer.audio.vad import synthesize_pcm16_tone
from vox_interviewer.config import Settings, get_settings
from vox_interviewer.livekit_worker import create_livekit_token
from vox_interviewer.pipeline.orchestrator import VoiceSessionOrchestrator
from vox_interviewer.storage.sqlite_store import SQLiteSessionStore
from vox_interviewer.stt.providers import build_stt_provider
from vox_interviewer.tts.providers import build_tts_provider

STATIC_DIR = Path(__file__).parent / "static"


class LiveKitTokenRequest(BaseModel):
    """Request body for generating a LiveKit WebRTC room token."""

    room_name: str
    identity: str = "candidate"


def create_app(
    settings: Settings | None = None,
    store: SQLiteSessionStore | None = None,
) -> FastAPI:
    """Create FastAPI app with dependency injection support for tests."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        app_inst.state.settings = cfg
        app_inst.state.store = store or SQLiteSessionStore(cfg.db_path)
        yield

    application = FastAPI(
        title="VoxInterviewer API",
        version="0.1.0",
        description="Real-Time AI System-Design Mock Interviewer (Streaming VAD, STT, TTS & Barge-In)",
        lifespan=lifespan,
    )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=(STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @application.get("/health")
    async def health() -> dict[str, Any]:
        c: Settings = application.state.settings
        return {
            "status": "ok",
            "stt_provider": c.stt_provider,
            "tts_provider": c.tts_provider,
            "llm_provider": c.llm_provider,
            "sample_rate": c.sample_rate,
            "vad_barge_in_ms": c.vad_barge_in_ms,
            "livekit_configured": bool(c.livekit_url and c.livekit_api_key and c.livekit_api_secret),
        }

    @application.get("/api/scenarios")
    async def list_scenarios() -> dict[str, Any]:
        return {
            "scenarios": [s.model_dump() for s in SCENARIOS.values()],
            "personas": PERSONAS,
        }

    @application.get("/api/sessions")
    async def list_sessions(limit: int = 20) -> dict[str, Any]:
        st: SQLiteSessionStore = application.state.store
        return {"sessions": st.list_sessions(limit=limit)}

    @application.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        st: SQLiteSessionStore = application.state.store
        sess = st.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return sess.model_dump()

    @application.post("/api/livekit/token")
    async def issue_livekit_token(req: LiveKitTokenRequest) -> dict[str, str]:
        c: Settings = application.state.settings
        if not (c.livekit_url and c.livekit_api_key and c.livekit_api_secret):
            raise HTTPException(
                status_code=400,
                detail="LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set.",
            )
        token = create_livekit_token(
            api_key=c.livekit_api_key,
            api_secret=c.livekit_api_secret,
            room_name=req.room_name,
            identity=req.identity,
        )
        return {"url": c.livekit_url, "room": req.room_name, "token": token}

    @application.websocket("/ws/interview/{session_id}")
    async def interview_ws(
        websocket: WebSocket,
        session_id: str,
        scenario_id: str = "hybrid_rag_search",
        persona: str = "staff_engineer",
    ) -> None:
        await websocket.accept()
        c: Settings = application.state.settings
        st: SQLiteSessionStore = application.state.store

        stt = build_stt_provider(
            provider=c.stt_provider,
            deepgram_api_key=c.deepgram_api_key,
            deepgram_model=c.deepgram_model,
            whisper_model_size=c.whisper_model_size,
        )
        tts = build_tts_provider(
            provider=c.tts_provider,
            piper_voice_path=c.piper_voice_path,
            cartesia_api_key=c.cartesia_api_key,
            cartesia_voice_id=c.cartesia_voice_id,
            elevenlabs_api_key=c.elevenlabs_api_key,
            elevenlabs_voice_id=c.elevenlabs_voice_id,
            openai_api_key=c.openai_api_key,
        )
        agent = InterviewerAgent(
            provider=c.llm_provider,
            model=c.llm_model,
            gemini_api_key=c.gemini_api_key,
            openai_api_key=c.openai_api_key,
            groq_api_key=c.groq_api_key,
        )

        async def _send(event: dict[str, Any]) -> None:
            await websocket.send_text(json.dumps(event))

        sid = session_id or uuid.uuid4().hex[:10]
        orchestrator = VoiceSessionOrchestrator(
            session_id=sid,
            scenario_id=scenario_id,
            persona=persona,
            settings=c,
            stt=stt,
            tts=tts,
            agent=agent,
            store=st,
            emit_event=_send,
        )
        await orchestrator.start_interview()

        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await orchestrator.handle_pcm_frame(msg["bytes"])
                elif msg.get("text") is not None:
                    payload = json.loads(msg["text"])
                    mtype = payload.get("type")
                    if mtype == "user_text":
                        text = str(payload.get("text", "")).strip()
                        if text:
                            await orchestrator.handle_user_utterance(text)
                    elif mtype == "simulate_barge_in":
                        # Feed 220ms of speech-band PCM frames directly into VAD to test live barge-in
                        speech_pcm = synthesize_pcm16_tone(
                            duration_ms=c.vad_barge_in_ms + 40,
                            sample_rate=c.sample_rate,
                            amplitude=0.22,
                        )
                        frame_bytes = int(c.sample_rate * c.frame_duration_ms / 1000) * 2
                        for i in range(0, len(speech_pcm), frame_bytes):
                            await orchestrator.handle_pcm_frame(speech_pcm[i : i + frame_bytes])
        except WebSocketDisconnect:
            pass
        finally:
            await orchestrator.close()

    return application


app = create_app()
