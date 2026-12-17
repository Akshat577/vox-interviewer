"""SQLite persistence for interview sessions, transcripts, rubric scores, and telemetry."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from vox_interviewer.models import (
    ArchitectureGraph,
    InterviewStage,
    RubricScore,
    SessionState,
    TranscriptEntry,
    TurnTelemetry,
)


class SQLiteSessionStore:
    """Thread-safe SQLite store for mock interview sessions and live state."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._mem_conn: sqlite3.Connection | None = None
        if db_path == ":memory:":
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem_conn.row_factory = sqlite3.Row
        else:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    scenario_id TEXT NOT NULL,
                    scenario_title TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    rubric_json TEXT NOT NULL,
                    architecture_json TEXT NOT NULL,
                    transcript_json TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            if self._mem_conn is None:
                conn.close()

    def save_session(self, state: SessionState) -> None:
        """Upsert full SessionState snapshot."""
        rubric_json = json.dumps({k: v.model_dump() for k, v in state.rubric.items()})
        arch_json = state.architecture.model_dump_json()
        transcript_json = json.dumps([t.model_dump() for t in state.transcript])
        telemetry_json = json.dumps([t.model_dump() for t in state.telemetry])

        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, scenario_id, scenario_title, persona, stage,
                    rubric_json, architecture_json, transcript_json, telemetry_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    stage=excluded.stage,
                    rubric_json=excluded.rubric_json,
                    architecture_json=excluded.architecture_json,
                    transcript_json=excluded.transcript_json,
                    telemetry_json=excluded.telemetry_json
                """,
                (
                    state.session_id,
                    state.scenario_id,
                    state.scenario_title,
                    state.persona,
                    state.stage.value,
                    rubric_json,
                    arch_json,
                    transcript_json,
                    telemetry_json,
                    state.created_at,
                ),
            )
            conn.commit()
        finally:
            if self._mem_conn is None:
                conn.close()

    def get_session(self, session_id: str) -> SessionState | None:
        """Fetch a persisted session by ID."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        finally:
            if self._mem_conn is None:
                conn.close()
        if row is None:
            return None
        rubric_raw = json.loads(row["rubric_json"])
        return SessionState(
            session_id=row["session_id"],
            scenario_id=row["scenario_id"],
            scenario_title=row["scenario_title"],
            persona=row["persona"],
            stage=InterviewStage(row["stage"]),
            rubric={k: RubricScore.model_validate(v) for k, v in rubric_raw.items()},
            architecture=ArchitectureGraph.model_validate_json(row["architecture_json"]),
            transcript=[TranscriptEntry.model_validate(t) for t in json.loads(row["transcript_json"])],
            telemetry=[TurnTelemetry.model_validate(t) for t in json.loads(row["telemetry_json"])],
            created_at=row["created_at"],
        )

    def list_sessions(self, limit: int = 20) -> list[dict]:
        """Return lightweight summaries of recent interview sessions."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT session_id, scenario_id, scenario_title, persona, stage, created_at "
                "FROM sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        finally:
            if self._mem_conn is None:
                conn.close()
        return [dict(r) for r in rows]
