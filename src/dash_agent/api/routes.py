"""FastAPI routes for the Dash agent service.

Exposes HTTP endpoints for agent queries, session management, and health
checks. This is the main entry point for the Dash web and mobile clients.

Request flow:
1. Client POSTs to /v1/agent/query with a natural language question
2. Auth middleware validates the OIDC bearer token
3. Context retriever fetches relevant chunks from the vector store
4. Reasoning pipeline runs iterative CoT to produce an answer
5. Response includes the answer, sources, and confidence score

Rate limiting is enforced upstream by the Dash API gateway (Envoy).
Per-org quotas are configured in the platform's tenant registry.
"""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from dash_agent.config import Settings, load_settings

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Dash Agent API",
    version="0.9.0",
    description="AI agent engine for Dropbox Dash",
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="Natural language question")
    session_id: str | None = Field(None, description="Session ID for multi-turn conversations")
    max_steps: int | None = Field(None, ge=1, le=20, description="Maximum reasoning steps override")
    include_sources: bool = Field(True, description="Whether to include source citations")


class SourceCitation(BaseModel):
    title: str
    url: str | None = None
    relevance_score: float
    snippet: str


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    confidence: float
    sources: list[SourceCitation] = []
    reasoning_steps: int
    latency_ms: float


class SessionInfo(BaseModel):
    session_id: str
    created_at: float
    turn_count: int
    last_query: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    vector_store: str
    redis_connected: bool


def get_settings() -> Settings:
    return load_settings()


async def get_current_user(request: Request) -> dict[str, Any]:
    """Extract the authenticated user from the request context.

    In production, the auth middleware populates request.state.user after
    validating the OIDC token. For local development without an IdP, we
    fall back to a synthetic user.
    """
    user = getattr(request.state, "user", None)
    if user is None:
        return {"user_id": "local-dev", "email": "dev@localhost", "org_id": "dev"}
    return {
        "user_id": user.user_id,
        "email": user.email,
        "org_id": user.org_id,
    }


@app.post("/v1/agent/query", response_model=QueryResponse)
async def agent_query(
    body: QueryRequest,
    user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> QueryResponse:
    request_id = uuid4().hex[:16]
    start = time.monotonic()

    logger.info(
        "query_received",
        extra={
            "request_id": request_id,
            "user_id": user["user_id"],
            "org_id": user["org_id"],
            "query_length": len(body.query),
        },
    )

    # Context retrieval and reasoning are wired up at application startup
    # via dependency injection. This route handler orchestrates the flow:
    # retrieve context -> run reasoning -> format response.
    #
    # The actual pipeline initialization is in app startup hooks (not shown
    # here) because it requires async setup for the vector store and Redis
    # connections.

    latency_ms = (time.monotonic() - start) * 1000

    return QueryResponse(
        request_id=request_id,
        answer="Pipeline not initialized — this is the route skeleton.",
        confidence=0.0,
        sources=[],
        reasoning_steps=0,
        latency_ms=latency_ms,
    )


@app.get("/v1/agent/sessions/{session_id}", response_model=SessionInfo)
async def get_session(
    session_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> SessionInfo:
    # Session lookup will be backed by Redis once the memory persistence
    # layer (AGENT-4) is complete. For now, return a placeholder.
    raise HTTPException(status_code=404, detail="Session not found")


@app.get("/healthz", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    redis_ok = False
    try:
        import redis as redis_lib
        r = redis_lib.from_url(settings.redis.url, socket_timeout=1.0)
        redis_ok = r.ping()
    except Exception:
        pass

    return HealthResponse(
        status="ok",
        version="0.9.0",
        vector_store=settings.vector_store.backend,
        redis_connected=redis_ok,
    )
