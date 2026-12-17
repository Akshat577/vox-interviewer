"""Curated System-Design and AI-Systems mock interview scenarios."""

from vox_interviewer.models import InterviewScenario

SCENARIOS: dict[str, InterviewScenario] = {
    "hybrid_rag_search": InterviewScenario(
        id="hybrid_rag_search",
        title="Multi-Tenant Hybrid RAG Search Engine",
        difficulty="Senior / Staff AI Engineer",
        prompt=(
            "Design a multi-tenant enterprise RAG search platform indexing 100M technical documents "
            "with sub-400ms p95 retrieval latency, strict document-level RBAC, and hallucination guardrails."
        ),
        expected_components=[
            "API Gateway",
            "Auth / RBAC Filter",
            "Redis Semantic Cache",
            "Qdrant Vector Index",
            "BM25 Sparse Index",
            "Cross-Encoder Reranker",
            "Kafka Ingestion Queue",
            "Evaluation / Guardrail Service",
        ],
        follow_up_probes=[
            "How do you enforce RBAC without post-filtering out all top-K results?",
            "What happens to p95 tail latency if the cross-encoder GPU pool saturates at 5k QPS?",
            "How do you handle document deletions and ACL updates consistently across dense and sparse indexes?",
        ],
    ),
    "realtime_voice_agent": InterviewScenario(
        id="realtime_voice_agent",
        title="Low-Latency Real-Time Voice Agent Platform",
        difficulty="Senior AI Systems Engineer",
        prompt=(
            "Design a real-time conversational voice agent platform handling 50,000 concurrent calls "
            "over WebRTC and SIP telephony with sub-500ms turn latency and instant mid-sentence barge-in."
        ),
        expected_components=[
            "WebRTC SFU / LiveKit",
            "SIP Telephony Gateway",
            "Silero VAD",
            "Streaming STT (Deepgram)",
            "LLM Orchestrator",
            "Streaming TTS (Cartesia)",
            "Redis Session State",
            "PostgreSQL Call Logs",
        ],
        follow_up_probes=[
            "How do you flush buffered TTS audio in the client jitter buffer when the user barges in?",
            "How do you prevent false barge-ins from echo leakage or background keyboard noise?",
            "How do you keep tool calls like database bookings from blocking the audio pipeline?",
        ],
    ),
    "llm_gateway_cache": InterviewScenario(
        id="llm_gateway_cache",
        title="Production LLM Gateway with Guardrails & Semantic Caching",
        difficulty="Mid / Senior AI Infrastructure Engineer",
        prompt=(
            "Design a drop-in OpenAI-compatible LLM gateway supporting 20k RPS, PII redaction, "
            "prompt-injection defense, semantic caching, and multi-provider circuit-breaker failover."
        ),
        expected_components=[
            "API Gateway / Proxy",
            "PII Redaction (Presidio)",
            "Prompt Injection Guardrail",
            "Redis Vector Cache",
            "Model Router",
            "Circuit Breaker",
            "vLLM / GPU Cluster",
            "OpenTelemetry / Langfuse",
        ],
        follow_up_probes=[
            "What cosine similarity threshold prevents serving stale or wrong semantic cache hits across tenants?",
            "How do you bound guardrail latency so PII scanning doesn't add 150ms to streaming TTFT?",
            "How do you handle token-bucket rate limiting across multi-region gateway replicas?",
        ],
    ),
    "distributed_rate_limiter": InterviewScenario(
        id="distributed_rate_limiter",
        title="Globally Distributed API Rate Limiter",
        difficulty="Senior Backend / Distributed Systems",
        prompt=(
            "Design a globally distributed rate limiter protecting multi-region microservices "
            "at 1M requests/sec with <5ms overhead and graceful degradation during Redis partitions."
        ),
        expected_components=[
            "API Gateway",
            "Load Balancer",
            "Token Bucket / Sliding Window",
            "Redis Cluster",
            "Local In-Memory Cache",
            "Consistent Hashing",
            "Circuit Breaker",
            "Metrics / Telemetry",
        ],
        follow_up_probes=[
            "Why choose sliding window counter or token bucket over fixed window under burst traffic?",
            "How do you prevent race conditions on concurrent Redis read-increment-expire operations?",
            "What is your fail-open vs fail-closed policy when a regional Redis shard goes unreachable?",
        ],
    ),
}

PERSONAS: dict[str, str] = {
    "staff_engineer": "Staff Systems Engineer (pragmatic, focused on bottlenecks, numbers, and failure modes)",
    "ai_lead": "Principal AI Platform Lead (focused on latency budgets, evals, and model-serving trade-offs)",
    "startup_cto": "Fast-Paced Startup CTO (focused on simplicity, cost-per-query, and ship velocity)",
}


def get_scenario(scenario_id: str) -> InterviewScenario:
    """Return scenario by ID or default to hybrid_rag_search."""
    return SCENARIOS.get(scenario_id, SCENARIOS["hybrid_rag_search"])
