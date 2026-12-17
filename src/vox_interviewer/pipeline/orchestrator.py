"""Real-time Bidirectional Voice Orchestrator with Async Cancellation Barge-In."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from vox_interviewer.agent.interviewer import (
    InterviewerAgent,
    advance_stage,
    count_filler_words,
    evaluate_rubric_turn,
    extract_architecture_update,
)
from vox_interviewer.agent.scenarios import get_scenario
from vox_interviewer.audio.vad import StreamingVAD, VADEventType, is_utterance_complete
from vox_interviewer.config import Settings
from vox_interviewer.models import (
    AgentTurnState,
    InterviewStage,
    SessionState,
    TranscriptEntry,
    TurnTelemetry,
)
from vox_interviewer.storage.sqlite_store import SQLiteSessionStore
from vox_interviewer.stt.providers import STTProvider
from vox_interviewer.tts.providers import TTSProvider

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]


class VoiceSessionOrchestrator:
    """Coordinates StreamingVAD -> STT -> Clause-Chunked LLM -> StreamingTTS with Barge-In."""

    def __init__(
        self,
        session_id: str,
        scenario_id: str,
        persona: str,
        settings: Settings,
        stt: STTProvider,
        tts: TTSProvider,
        agent: InterviewerAgent,
        store: SQLiteSessionStore,
        emit_event: EventEmitter,
    ) -> None:
        self.settings = settings
        self.stt = stt
        self.tts = tts
        self.agent = agent
        self.store = store
        self.emit = emit_event

        self.vad = StreamingVAD(
            sample_rate=settings.sample_rate,
            frame_duration_ms=settings.frame_duration_ms,
            rms_threshold=settings.vad_speech_rms_threshold,
            barge_in_ms=settings.vad_barge_in_ms,
            endpoint_silence_ms=settings.vad_endpoint_silence_ms,
            adaptive_endpointing=settings.adaptive_endpointing,
            soft_endpoint_ms=settings.vad_soft_endpoint_ms,
            hard_endpoint_ms=settings.vad_hard_endpoint_ms,
        )

        existing = store.get_session(session_id)
        if existing is not None:
            self.state = existing
        else:
            scenario = get_scenario(scenario_id)
            self.state = SessionState(
                session_id=session_id,
                scenario_id=scenario.id,
                scenario_title=scenario.title,
                persona=persona,
                stage=InterviewStage.INTRO,
                created_at=datetime.now(UTC).isoformat(),
            )
            store.save_session(self.state)

        self._speaking_task: asyncio.Task[None] | None = None
        self._active_turn_id: str | None = None
        self._active_full_text: str = ""
        self._active_spoken_chars: int = 0
        self._active_telemetry: TurnTelemetry | None = None
        self._user_speech_start_ts: float | None = None

    async def start_interview(self) -> None:
        """Send initial opening prompt if transcript is empty, else sync persisted state."""
        await self.emit({"type": "session_sync", "state": self.state.model_dump()})
        if not self.state.transcript:
            opening = self.agent.opening_message(self.state)
            await self._launch_assistant_speech(
                user_text="",
                stt_ms=0.0,
                scripted_text=opening,
            )

    async def handle_pcm_frame(self, pcm_bytes: bytes) -> None:
        """Process a 20ms PCM16 mic frame through StreamingVAD and handle barge-in."""
        agent_speaking = self.state.turn_state == AgentTurnState.SPEAKING
        vad_res = self.vad.process_frame(pcm_bytes, agent_speaking=agent_speaking)

        if vad_res.event == VADEventType.BARGE_IN:
            await self.trigger_barge_in()
            return

        if vad_res.event == VADEventType.SPEECH_START:
            self._user_speech_start_ts = time.perf_counter()
            self.state.turn_state = AgentTurnState.LISTENING
            await self.emit({"type": "turn_state", "turn_state": self.state.turn_state.value})
            return

        if vad_res.event == VADEventType.SOFT_ENDPOINT and vad_res.utterance_pcm:
            t_stt0 = time.perf_counter()
            partial_text = await self.stt.transcribe(
                vad_res.utterance_pcm, sample_rate=self.settings.sample_rate
            )
            stt_ms = round((time.perf_counter() - t_stt0) * 1000.0, 2)
            complete, reason = is_utterance_complete(partial_text)
            if complete:
                finalized = self.vad.resolve_soft_endpoint(is_complete=True)
                if finalized:
                    dur_s = max(0.2, len(finalized) / (self.settings.sample_rate * 2))
                    await self.handle_user_utterance(
                        partial_text.strip(), stt_ms=stt_ms, speech_duration_s=dur_s
                    )
            else:
                await self.emit(
                    {
                        "type": "vad_patience_extended",
                        "partial_text": partial_text,
                        "reason": reason,
                    }
                )
            return

        if vad_res.event == VADEventType.SPEECH_END and vad_res.utterance_pcm:
            dur_s = max(0.2, len(vad_res.utterance_pcm) / (self.settings.sample_rate * 2))
            t_stt0 = time.perf_counter()
            transcript = await self.stt.transcribe(
                vad_res.utterance_pcm, sample_rate=self.settings.sample_rate
            )
            stt_ms = round((time.perf_counter() - t_stt0) * 1000.0, 2)
            if transcript.strip():
                await self.handle_user_utterance(
                    transcript.strip(), stt_ms=stt_ms, speech_duration_s=dur_s
                )
            else:
                self.state.turn_state = AgentTurnState.IDLE
                await self.emit({"type": "turn_state", "turn_state": self.state.turn_state.value})

    async def trigger_barge_in(self) -> float | None:
        """Immediately cancel active LLM/TTS task and flush client playback queue."""
        if self._speaking_task is None or self._speaking_task.done():
            return None

        t0 = time.perf_counter()
        self._speaking_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._speaking_task
        cancel_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self.state.turn_state = AgentTurnState.INTERRUPTED
        if self._active_telemetry is not None:
            self._active_telemetry.interrupted = True
            self._active_telemetry.barge_in_cancel_ms = cancel_ms
            self._active_telemetry.spoken_chars = self._active_spoken_chars
            self.state.telemetry.append(self._active_telemetry)

        if self._active_full_text:
            spoken_prefix = self._active_full_text[: max(24, self._active_spoken_chars)].strip()
            self.state.transcript.append(
                TranscriptEntry(
                    turn_id=self._active_turn_id or uuid.uuid4().hex[:8],
                    role="assistant",
                    text=f"{spoken_prefix} [interrupted]",
                    stage=self.state.stage,
                    interrupted=True,
                    timestamp=datetime.now(UTC).isoformat(),
                )
            )

        self.store.save_session(self.state)
        await self.emit(
            {
                "type": "interrupt",
                "cancelled_turn_id": self._active_turn_id,
                "barge_in_cancel_ms": cancel_ms,
                "turn_state": AgentTurnState.LISTENING.value,
            }
        )
        self.state.turn_state = AgentTurnState.LISTENING
        self._speaking_task = None
        return cancel_ms

    async def handle_user_utterance(
        self,
        text: str,
        stt_ms: float = 0.0,
        speech_duration_s: float | None = None,
    ) -> None:
        """Handle finalized user speech or text utterance: update tools -> stream LLM+TTS."""
        if self._speaking_task is not None and not self._speaking_task.done():
            await self.trigger_barge_in()

        user_turn_id = uuid.uuid4().hex[:8]
        user_turns = sum(1 for t in self.state.transcript if t.role == "user") + 1
        self.state.stage = advance_stage(self.state.stage, user_turns)
        self.state.transcript.append(
            TranscriptEntry(
                turn_id=user_turn_id,
                role="user",
                text=text,
                stage=self.state.stage,
                timestamp=datetime.now(UTC).isoformat(),
            )
        )

        # Live tool execution: architecture diagram + 5-axis rubric update
        self.state.architecture = extract_architecture_update(text, self.state.architecture)
        self.state.rubric = evaluate_rubric_turn(text, self.state)
        self.store.save_session(self.state)

        fillers = count_filler_words(text)
        est_dur = speech_duration_s or max(1.0, len(text.split()) / 2.4)
        wpm = round((len(text.split()) / est_dur) * 60.0, 1)

        await self.emit(
            {
                "type": "user_transcript",
                "turn_id": user_turn_id,
                "text": text,
                "stage": self.state.stage.value,
                "filler_word_count": fillers,
                "words_per_minute": wpm,
            }
        )
        await self.emit({"type": "architecture_update", "architecture": self.state.architecture.model_dump()})
        await self.emit(
            {
                "type": "rubric_update",
                "rubric": {k: v.model_dump() for k, v in self.state.rubric.items()},
            }
        )

        await self._launch_assistant_speech(
            user_text=text,
            stt_ms=stt_ms,
            filler_count=fillers,
            wpm=wpm,
        )

    async def _launch_assistant_speech(
        self,
        user_text: str,
        stt_ms: float = 0.0,
        filler_count: int = 0,
        wpm: float = 0.0,
        scripted_text: str | None = None,
    ) -> None:
        turn_id = uuid.uuid4().hex[:8]
        self._active_turn_id = turn_id
        self._active_full_text = ""
        self._active_spoken_chars = 0
        self._active_telemetry = TurnTelemetry(
            turn_id=turn_id,
            stage=self.state.stage,
            stt_ms=stt_ms,
            filler_word_count=filler_count,
            words_per_minute=wpm,
        )
        self.state.turn_state = AgentTurnState.THINKING
        await self.emit({"type": "turn_state", "turn_state": AgentTurnState.THINKING.value})

        async def _speak_loop() -> None:
            t_start = time.perf_counter()
            first_clause_ts: float | None = None
            first_audio_ts: float | None = None
            collected_clauses: list[str] = []

            async def _clause_gen() -> Any:
                if scripted_text is not None:
                    yield scripted_text
                else:
                    async for cl in self.agent.stream_response_clauses(user_text, self.state):
                        yield cl

            async for clause in _clause_gen():
                if first_clause_ts is None:
                    first_clause_ts = time.perf_counter()
                    if self._active_telemetry:
                        self._active_telemetry.llm_ttft_ms = round(
                            (first_clause_ts - t_start) * 1000.0, 2
                        )
                    self.state.turn_state = AgentTurnState.SPEAKING
                    await self.emit({"type": "turn_state", "turn_state": AgentTurnState.SPEAKING.value})

                collected_clauses.append(clause)
                self._active_full_text = " ".join(collected_clauses)
                await self.emit(
                    {
                        "type": "assistant_text_delta",
                        "turn_id": turn_id,
                        "delta": clause,
                        "full_text": self._active_full_text,
                    }
                )

                t_tts_start = time.perf_counter()
                async for pcm_chunk in self.tts.synthesize_stream(
                    clause, sample_rate=self.settings.sample_rate
                ):
                    if first_audio_ts is None:
                        first_audio_ts = time.perf_counter()
                        if self._active_telemetry:
                            self._active_telemetry.tts_ttfb_ms = round(
                                (first_audio_ts - t_tts_start) * 1000.0, 2
                            )
                            self._active_telemetry.e2e_ttfa_ms = round(
                                stt_ms + (first_audio_ts - t_start) * 1000.0, 2
                            )
                    await self.emit(
                        {
                            "type": "audio_chunk",
                            "turn_id": turn_id,
                            "sample_rate": self.settings.sample_rate,
                            "pcm_b64": base64.b64encode(pcm_chunk).decode("ascii"),
                        }
                    )
                self._active_spoken_chars = len(self._active_full_text)

            # Completed naturally without interruption
            if self._active_telemetry:
                self._active_telemetry.spoken_chars = len(self._active_full_text)
                self._active_telemetry.total_chars = len(self._active_full_text)
                self.state.telemetry.append(self._active_telemetry)
            self.state.transcript.append(
                TranscriptEntry(
                    turn_id=turn_id,
                    role="assistant",
                    text=self._active_full_text,
                    stage=self.state.stage,
                    interrupted=False,
                    timestamp=datetime.now(UTC).isoformat(),
                )
            )
            self.state.turn_state = AgentTurnState.IDLE
            self.store.save_session(self.state)
            await self.emit(
                {
                    "type": "assistant_turn_end",
                    "turn_id": turn_id,
                    "telemetry": (
                        self._active_telemetry.model_dump() if self._active_telemetry else None
                    ),
                    "turn_state": AgentTurnState.IDLE.value,
                }
            )

        self._speaking_task = asyncio.create_task(_speak_loop())

    async def wait_until_idle(self) -> None:
        """Await completion of any active speaking task (useful for deterministic tests)."""
        if self._speaking_task is not None and not self._speaking_task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await self._speaking_task

    async def close(self) -> None:
        """Clean up active async tasks on WebSocket disconnect."""
        if self._speaking_task is not None and not self._speaking_task.done():
            self._speaking_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._speaking_task
