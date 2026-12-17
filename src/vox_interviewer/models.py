"""Core Pydantic models for VoxInterviewer."""

from enum import StrEnum

from pydantic import BaseModel, Field


class InterviewStage(StrEnum):
    """Structured phases of a system-design mock interview."""

    INTRO = "intro"
    REQUIREMENTS = "requirements"
    HIGH_LEVEL_DESIGN = "high_level_design"
    DEEP_DIVE = "deep_dive"
    DEBRIEF = "debrief"


class AgentTurnState(StrEnum):
    """Real-time turn-taking state machine."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


class RubricScore(BaseModel):
    """Live score on one of five system-design evaluation dimensions."""

    dimension: str
    score: int = Field(..., ge=1, le=5)
    evidence: str


class ArchitectureGraph(BaseModel):
    """Live Mermaid architecture diagram extracted from candidate speech."""

    nodes: list[str] = Field(default_factory=list)
    edges: list[str] = Field(default_factory=list)
    mermaid: str = "flowchart LR\n  User[Client] --> API[API Gateway]"
    notes: list[str] = Field(default_factory=list)


class TurnTelemetry(BaseModel):
    """Per-turn streaming audio and model latency telemetry."""

    turn_id: str
    stage: InterviewStage
    stt_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    tts_ttfb_ms: float = 0.0
    e2e_ttfa_ms: float = 0.0
    barge_in_cancel_ms: float | None = None
    interrupted: bool = False
    filler_word_count: int = 0
    words_per_minute: float = 0.0
    spoken_chars: int = 0
    total_chars: int = 0


class TranscriptEntry(BaseModel):
    """A single conversational turn in the interview transcript."""

    turn_id: str
    role: str  # user | assistant | system
    text: str
    stage: InterviewStage
    interrupted: bool = False
    timestamp: str


class InterviewScenario(BaseModel):
    """Pre-configured system-design or AI-systems interview prompt."""

    id: str
    title: str
    difficulty: str
    prompt: str
    expected_components: list[str]
    follow_up_probes: list[str]


class SessionState(BaseModel):
    """Full live or persisted interview session snapshot."""

    session_id: str
    scenario_id: str
    scenario_title: str
    persona: str
    stage: InterviewStage
    turn_state: AgentTurnState = AgentTurnState.IDLE
    rubric: dict[str, RubricScore] = Field(default_factory=dict)
    architecture: ArchitectureGraph = Field(default_factory=ArchitectureGraph)
    transcript: list[TranscriptEntry] = Field(default_factory=list)
    telemetry: list[TurnTelemetry] = Field(default_factory=list)
    created_at: str


class VoiceBenchmarkReport(BaseModel):
    """Automated voice pipeline benchmark metrics."""

    generated_at: str
    vad_onset_latency_ms: float
    barge_in_cancel_p50_ms: float
    barge_in_cancel_p95_ms: float
    non_streaming_ttfa_ms: float
    clause_streaming_ttfa_ms: float
    ttfa_speedup_factor: float
    rubric_tool_call_accuracy: float
    sessions_persisted: int
    gate_passed: bool
    gate_checks: list[str]
