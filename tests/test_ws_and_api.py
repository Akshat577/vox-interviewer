"""Integration tests for FastAPI REST endpoints, LiveKit JWT, and WebSocket voice turns."""

import json

from fastapi.testclient import TestClient

from vox_interviewer.api.app import create_app
from vox_interviewer.config import Settings
from vox_interviewer.livekit_worker import create_livekit_token
from vox_interviewer.storage.sqlite_store import SQLiteSessionStore


def test_rest_and_websocket_interview_flow(tmp_path) -> None:
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        reports_dir=str(tmp_path / "reports"),
        livekit_url="wss://demo.livekit.cloud",
        livekit_api_key="devkey",
        livekit_api_secret="secret1234567890",
    )
    store = SQLiteSessionStore(settings.db_path)
    app = create_app(settings=settings, store=store)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["livekit_configured"] is True

        sc = client.get("/api/scenarios")
        assert sc.status_code == 200
        assert len(sc.json()["scenarios"]) == 4

        tok = client.post(
            "/api/livekit/token",
            json={"room_name": "room-1", "identity": "akshat"},
        )
        assert tok.status_code == 200
        assert tok.json()["token"].count(".") == 2

        # Verify standalone token helper matches
        jwt_val = create_livekit_token("devkey", "secret1234567890", "room-1", "akshat")
        assert jwt_val.count(".") == 2

        with client.websocket_connect("/ws/interview/ws-test-1?scenario_id=hybrid_rag_search") as ws:
            # Consume initial session_sync + opening prompt audio/turn_end
            saw_end = False
            for _ in range(220):
                raw = ws.receive_text()
                msg = json.loads(raw)
                if msg.get("type") == "assistant_turn_end":
                    saw_end = True
                    break
            assert saw_end is True

            # Send a candidate answer and confirm rubric + architecture + assistant reply
            ws.send_text(
                json.dumps(
                    {
                        "type": "user_text",
                        "text": "We target 5k QPS with Redis semantic cache, Qdrant, and circuit breaker.",
                    }
                )
            )
            seen_types: set[str] = set()
            for _ in range(220):
                msg = json.loads(ws.receive_text())
                seen_types.add(msg["type"])
                if msg["type"] == "assistant_turn_end":
                    break
            assert {"user_transcript", "architecture_update", "rubric_update", "audio_chunk", "assistant_turn_end"} <= seen_types

            # Trigger barge-in while speaking a new turn
            ws.send_text(
                json.dumps(
                    {
                        "type": "user_text",
                        "text": "Next let's shard Qdrant and add Kafka ingestion queues.",
                    }
                )
            )
            # Wait for first audio chunk then interrupt
            for _ in range(40):
                msg = json.loads(ws.receive_text())
                if msg["type"] == "audio_chunk":
                    break
            ws.send_text(json.dumps({"type": "simulate_barge_in"}))
            interrupted = False
            for _ in range(40):
                msg = json.loads(ws.receive_text())
                if msg["type"] == "interrupt":
                    interrupted = True
                    break
            assert interrupted is True

        sess_res = client.get("/api/sessions/ws-test-1")
        assert sess_res.status_code == 200
        assert len(sess_res.json()["telemetry"]) >= 2
