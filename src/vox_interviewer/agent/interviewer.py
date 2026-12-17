"""Clause-streaming System-Design Interviewer Agent with live Rubric & Architecture tools."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator

import httpx

from vox_interviewer.agent.scenarios import PERSONAS, get_scenario
from vox_interviewer.models import (
    ArchitectureGraph,
    InterviewStage,
    RubricScore,
    SessionState,
)

FILLER_RE = re.compile(r"\b(?:um+|uh+|like|basically|actually|you know|sort of)\b", re.IGNORECASE)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

COMPONENT_KEYWORDS: list[tuple[str, str]] = [
    ("api gateway", "APIGW[API Gateway]"),
    ("gateway", "APIGW[API Gateway]"),
    ("load balancer", "LB[Load Balancer]"),
    ("redis", "REDIS[(Redis Cache)]"),
    ("semantic cache", "REDIS[(Redis Semantic Cache)]"),
    ("qdrant", "QDR[(Qdrant Hybrid Index)]"),
    ("vector", "VDB[(Vector DB)]"),
    ("bm25", "BM25[(BM25 Sparse Index)]"),
    ("rerank", "RER[Cross-Encoder Reranker]"),
    ("cross-encoder", "RER[Cross-Encoder Reranker]"),
    ("kafka", "KAFKA[[Kafka Event Queue]]"),
    ("queue", "QUEUE[[Async Queue]]"),
    ("postgres", "PG[(PostgreSQL)]"),
    ("shard", "SHARD[Sharded Storage]"),
    ("consistent hash", "CHASH[Consistent Hashing Ring]"),
    ("circuit breaker", "CB{Circuit Breaker}"),
    ("webrtc", "RTC[WebRTC SFU / LiveKit]"),
    ("livekit", "RTC[WebRTC SFU / LiveKit]"),
    ("vad", "VAD[Silero VAD]"),
    ("deepgram", "STT[Streaming STT]"),
    ("stt", "STT[Streaming STT]"),
    ("cartesia", "TTS[Streaming TTS]"),
    ("tts", "TTS[Streaming TTS]"),
    ("presidio", "PII[PII Guardrail]"),
    ("guardrail", "GRD{Guardrail Proxy}"),
    ("rate limit", "RL[Rate Limiter]"),
    ("vllm", "LLM[vLLM Serving Cluster]"),
    ("langfuse", "OBS[Observability / Tracing]"),
    ("telemetry", "OBS[Observability / Tracing]"),
]


def count_filler_words(text: str) -> int:
    """Count hesitation / filler words in candidate speech."""
    return len(FILLER_RE.findall(text))


def extract_architecture_update(
    transcript_text: str,
    current_graph: ArchitectureGraph,
) -> ArchitectureGraph:
    """Tool: extract system components mentioned by candidate and update live Mermaid graph."""
    lower = transcript_text.lower()
    nodes = list(current_graph.nodes)
    seen_ids = {n.split("[")[0].split("(")[0].split("{")[0] for n in nodes}
    added_nodes: list[str] = []

    for kw, node_def in COMPONENT_KEYWORDS:
        node_id = node_def.split("[")[0].split("(")[0].split("{")[0]
        if kw in lower and node_id not in seen_ids:
            nodes.append(node_def)
            seen_ids.add(node_id)
            added_nodes.append(node_id)

    if not nodes:
        nodes = ["Client[Client App]", "APIGW[API Gateway]"]

    # Build clean directed edges connecting discovered pipeline stages sequentially
    edges: list[str] = []
    node_ids = [n.split("[")[0].split("(")[0].split("{")[0] for n in nodes]
    if "Client" not in node_ids:
        full_nodes = ["Client[Candidate / Client]"] + nodes
        full_ids = ["Client"] + node_ids
    else:
        full_nodes = nodes
        full_ids = node_ids

    for i in range(len(full_ids) - 1):
        edges.append(f"  {full_ids[i]} --> {full_ids[i + 1]}")

    mermaid_lines = ["flowchart LR"] + [f"  {n}" for n in full_nodes] + edges
    notes = list(current_graph.notes)
    if added_nodes:
        notes.append(f"Detected components: {', '.join(added_nodes)}")

    return ArchitectureGraph(
        nodes=nodes,
        edges=edges,
        mermaid="\n".join(mermaid_lines),
        notes=notes[-6:],
    )


def evaluate_rubric_turn(
    user_text: str,
    state: SessionState,
) -> dict[str, RubricScore]:
    """Tool: incrementally update the 5-axis system design rubric from candidate response."""
    lower = user_text.lower()
    rubric = dict(state.rubric)
    words = len(user_text.split())

    def _bump(dim: str, delta: int, evidence: str, floor: int = 1) -> None:
        prev = rubric.get(dim)
        base = prev.score if prev else floor
        new_score = max(1, min(5, base + delta))
        rubric[dim] = RubricScore(dimension=dim, score=new_score, evidence=evidence[:140])

    has_scale_metrics = any(
        k in lower for k in ["qps", "rps", "latency", "ms", "p95", "p99", "sla", "throughput", "million", "concurrent"]
    )
    if has_scale_metrics:
        _bump("Requirements & Scoping", 3 if words > 10 else 2, f"Quantified scale/SLA: {user_text[:100]}")
    elif "Requirements & Scoping" not in rubric:
        _bump("Requirements & Scoping", 0, "Awaiting concrete QPS/latency/scale targets.", floor=1)

    n_comps = len(state.architecture.nodes)
    if n_comps >= 5:
        _bump(
            "System Architecture",
            4 if "System Architecture" not in rubric else 1,
            f"Identified {n_comps} components: {', '.join(n.split('[')[0] for n in state.architecture.nodes[:5])}",
            floor=1,
        )
    elif n_comps >= 3:
        _bump(
            "System Architecture",
            2 if "System Architecture" not in rubric else 1,
            f"Identified {n_comps} components: {', '.join(n.split('[')[0] for n in state.architecture.nodes[:5])}",
            floor=1,
        )
    elif "System Architecture" not in rubric:
        _bump("System Architecture", 1 if words >= 12 else 0, "Initial component topology discussed.", floor=1)

    scale_hits = sum(
        1
        for k in ["shard", "partition", "cache", "redis", "index", "bm25", "qdrant", "consistent hash", "replication", "lua", "token bucket", "sliding window"]
        if k in lower
    )
    if scale_hits >= 2:
        _bump("Scalability & Data", 3 if "Scalability & Data" not in rubric else 2, f"Detailed scaling/data path: {user_text[:100]}")
    elif scale_hits == 1:
        _bump("Scalability & Data", 2 if "Scalability & Data" not in rubric else 1, f"Addressed data/scaling mechanism: {user_text[:100]}")
    elif "Scalability & Data" not in rubric:
        _bump("Scalability & Data", 0, "Pending sharding, caching, or indexing strategy.", floor=1)

    rel_hits = sum(
        1
        for k in ["failover", "circuit breaker", "retry", "timeout", "barge-in", "dead letter", "backpressure", "availability", "guardrail", "fail-open", "pii", "rbac", "degradation", "isolation"]
        if k in lower
    )
    if rel_hits >= 2:
        _bump("Reliability & Fault Tolerance", 3 if "Reliability & Fault Tolerance" not in rubric else 2, f"Covered resilience & safety: {user_text[:100]}")
    elif rel_hits == 1:
        _bump("Reliability & Fault Tolerance", 2 if "Reliability & Fault Tolerance" not in rubric else 1, f"Covered failure handling: {user_text[:100]}")
    elif "Reliability & Fault Tolerance" not in rubric:
        _bump("Reliability & Fault Tolerance", 0, "Pending failure modes & graceful degradation.", floor=1)

    fillers = count_filler_words(user_text)
    has_tradeoff = any(
        k in lower for k in ["trade-off", "tradeoff", "trading", "versus", "vs", "instead of", "because", "risk", "overhead"]
    )
    if has_tradeoff:
        _bump("Trade-offs & Clarity", 3 if fillers <= 1 else 2, f"Articulated trade-offs ({fillers} fillers).")
    elif "Trade-offs & Clarity" not in rubric:
        _bump("Trade-offs & Clarity", 1 if (words >= 15 and fillers == 0) else 0, f"Baseline clarity check ({fillers} fillers).", floor=1)

    return rubric


def advance_stage(stage: InterviewStage, user_turn_count: int) -> InterviewStage:
    """Progress interview stages logically across candidate turns."""
    if user_turn_count <= 1:
        return InterviewStage.REQUIREMENTS
    if user_turn_count == 2:
        return InterviewStage.HIGH_LEVEL_DESIGN
    if user_turn_count in {3, 4}:
        return InterviewStage.DEEP_DIVE
    return InterviewStage.DEBRIEF


class InterviewerAgent:
    """Generates clause-streamed interviewer responses via Gemini, OpenAI, Groq, or rule-based engine."""

    def __init__(
        self,
        provider: str = "rule_based",
        model: str = "gemini-2.5-flash",
        gemini_api_key: str | None = None,
        openai_api_key: str | None = None,
        groq_api_key: str | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.gemini_api_key = gemini_api_key
        self.openai_api_key = openai_api_key
        self.groq_api_key = groq_api_key

    def opening_message(self, state: SessionState) -> str:
        """Return concise spoken opening prompt for the chosen scenario."""
        scenario = get_scenario(state.scenario_id)
        return (
            f"Welcome to your system design interview. Today's problem is: {scenario.title}. "
            f"{scenario.prompt} Start by clarifying functional and non-functional requirements like QPS and latency targets."
        )

    @staticmethod
    def _system_prompt(state: SessionState) -> str:
        scenario = get_scenario(state.scenario_id)
        persona_desc = PERSONAS.get(state.persona, PERSONAS["staff_engineer"])
        return (
            f"You are a {persona_desc} conducting a live voice system-design interview.\n"
            f"Scenario: {scenario.title} — {scenario.prompt}\n"
            f"Current stage: {state.stage.value}\n"
            f"Components detected so far: {', '.join(state.architecture.nodes)}\n"
            "Rules for natural voice conversation:\n"
            "1. Keep your reply concise (2 to 3 crisp sentences, no markdown bullets or code blocks).\n"
            "2. Acknowledge one specific point the candidate just made, then ask ONE targeted follow-up probe.\n"
            "3. Push for concrete numbers (QPS, p95 latency, memory/storage sizing, or failure recovery)."
        )

    async def stream_response_clauses(
        self,
        user_text: str,
        state: SessionState,
    ) -> AsyncIterator[str]:
        """Yield complete spoken clauses as soon as they finish streaming from the LLM."""
        if self.provider == "gemini" and self.gemini_api_key:
            async for clause in self._stream_gemini_clauses(user_text, state):
                yield clause
            return
        if self.provider == "openai" and self.openai_api_key:
            async for clause in self._stream_openai_compat_clauses(
                user_text,
                state,
                base_url="https://api.openai.com/v1",
                api_key=self.openai_api_key,
                model="gpt-4o-mini",
            ):
                yield clause
            return
        if self.provider == "groq" and self.groq_api_key:
            async for clause in self._stream_openai_compat_clauses(
                user_text,
                state,
                base_url="https://api.groq.com/openai/v1",
                api_key=self.groq_api_key,
                model="llama-3.3-70b-versatile",
            ):
                yield clause
            return

        async for clause in self._stream_rule_based_clauses(user_text, state):
            yield clause

    async def _stream_rule_based_clauses(
        self,
        user_text: str,
        state: SessionState,
    ) -> AsyncIterator[str]:
        """Deterministic, scenario-aware clause streamer for zero-API testing & demos."""
        scenario = get_scenario(state.scenario_id)
        lower = user_text.lower()
        nodes = [n.split("[")[0] for n in state.architecture.nodes]
        probe_idx = min(len(scenario.follow_up_probes) - 1, max(0, len(state.telemetry)))
        probe = scenario.follow_up_probes[probe_idx]

        if state.stage == InterviewStage.REQUIREMENTS:
            c1 = (
                "Good start on scoping the traffic and latency envelope."
                if any(k in lower for k in ["qps", "ms", "latency", "rps"])
                else "Let's pin down exact numbers before jumping into boxes."
            )
            c2 = "What peak QPS, p95 latency budget, and corpus or state size are we designing for?"
            c3 = "Once you lock those constraints, walk me through the high-level request path."
        elif state.stage == InterviewStage.HIGH_LEVEL_DESIGN:
            comp_str = ", ".join(nodes[:3]) if nodes else "the entry gateway"
            c1 = f"That high-level flow around {comp_str} makes sense."
            c2 = probe
            c3 = "Be explicit about the data store schema and caching strategy."
        elif state.stage == InterviewStage.DEEP_DIVE:
            c1 = "Let's stress-test the critical bottleneck in that architecture."
            c2 = probe
            c3 = "How does the system degrade gracefully if that component stalls or drops packets?"
        else:
            avg = (
                sum(r.score for r in state.rubric.values()) / max(1, len(state.rubric))
                if state.rubric
                else 3.5
            )
            c1 = f"We're at time—solid structured walkthrough averaging {avg:.1f} out of 5 across the rubric."
            c2 = "Your architecture covered key components, though probing tail-latency bounds and failure isolation would make it even sharper."
            c3 = "You can review the full rubric scorecard and Mermaid diagram on your dashboard now."

        for clause in (c1, c2, c3):
            await asyncio.sleep(0.012)
            yield clause

    async def _stream_openai_compat_clauses(
        self,
        user_text: str,
        state: SessionState,
        base_url: str,
        api_key: str,
        model: str,
    ) -> AsyncIterator[str]:
        messages = [{"role": "system", "content": self._system_prompt(state)}]
        for entry in state.transcript[-6:]:
            messages.append({"role": entry.role, "content": entry.text})
        messages.append({"role": "user", "content": user_text})

        buf = ""
        async with httpx.AsyncClient(timeout=45.0) as client, client.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "temperature": 0.4, "stream": True, "messages": messages},
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta", {}).get("content", "")
                if not delta:
                    continue
                buf += delta
                parts = SENTENCE_BOUNDARY_RE.split(buf)
                if len(parts) > 1:
                    for complete in parts[:-1]:
                        if complete.strip():
                            yield complete.strip()
                    buf = parts[-1]
        if buf.strip():
            yield buf.strip()

    async def _stream_gemini_clauses(
        self,
        user_text: str,
        state: SessionState,
    ) -> AsyncIterator[str]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:streamGenerateContent?alt=sse&key={self.gemini_api_key}"
        )
        history = "\n".join(f"{e.role.upper()}: {e.text}" for e in state.transcript[-6:])
        prompt = f"{self._system_prompt(state)}\n\nRECENT TRANSCRIPT:\n{history}\nCANDIDATE: {user_text}"

        buf = ""
        async with httpx.AsyncClient(timeout=45.0) as client, client.stream(
            "POST",
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.4},
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = json.loads(line[6:])
                cands = payload.get("candidates", [])
                delta = cands[0]["content"]["parts"][0].get("text", "") if cands else ""
                if not delta:
                    continue
                buf += delta
                parts = SENTENCE_BOUNDARY_RE.split(buf)
                if len(parts) > 1:
                    for complete in parts[:-1]:
                        if complete.strip():
                            yield complete.strip()
                    buf = parts[-1]
        if buf.strip():
            yield buf.strip()
