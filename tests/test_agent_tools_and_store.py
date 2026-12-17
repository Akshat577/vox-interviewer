"""Unit tests for live architecture extraction, rubric scoring, and SQLite persistence."""

from datetime import UTC, datetime
from pathlib import Path

from vox_interviewer.agent.interviewer import (
    count_filler_words,
    evaluate_rubric_turn,
    extract_architecture_update,
)
from vox_interviewer.eval.benchmark import validate_rubric_against_gold
from vox_interviewer.models import InterviewStage, SessionState
from vox_interviewer.storage.sqlite_store import SQLiteSessionStore


def test_architecture_and_rubric_tools_update_and_persist() -> None:
    store = SQLiteSessionStore(":memory:")
    state = SessionState(
        session_id="sess-1",
        scenario_id="hybrid_rag_search",
        scenario_title="Multi-Tenant Hybrid RAG Search Engine",
        persona="staff_engineer",
        stage=InterviewStage.HIGH_LEVEL_DESIGN,
        created_at=datetime.now(UTC).isoformat(),
    )

    utterance = (
        "We need 10k QPS and p95 latency under 300ms. "
        "I will use an API gateway, Redis semantic cache, Qdrant vector and BM25 index, "
        "plus a cross-encoder reranker and circuit breaker for failover because tail latency matters."
    )
    state.architecture = extract_architecture_update(utterance, state.architecture)
    state.rubric = evaluate_rubric_turn(utterance, state)
    store.save_session(state)

    loaded = store.get_session("sess-1")
    assert loaded is not None
    assert "flowchart LR" in loaded.architecture.mermaid
    node_ids = {n.split("[")[0].split("(")[0].split("{")[0] for n in loaded.architecture.nodes}
    assert {"APIGW", "REDIS", "QDR", "BM25", "RER", "CB"} <= node_ids
    assert len(loaded.rubric) == 5
    assert loaded.rubric["Requirements & Scoping"].score >= 4
    assert loaded.rubric["Scalability & Data"].score >= 3
    assert loaded.rubric["Reliability & Fault Tolerance"].score >= 3


def test_filler_word_counter() -> None:
    assert count_filler_words("Um, we basically use like Redis and uh Qdrant.") == 4


def test_rubric_correlates_with_human_gold_set() -> None:
    gold_path = Path(__file__).resolve().parents[1] / "data" / "eval" / "rubric_gold_set.json"
    metrics = validate_rubric_against_gold(gold_path)
    assert metrics["within_1pt_acc"] >= 0.85
    assert metrics["pearson_r"] >= 0.85

