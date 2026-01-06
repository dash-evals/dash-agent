"""Central configuration for the dash-agent service.

All settings are loaded from environment variables with sensible defaults for
local development. In production, these are injected via the Dash platform's
deployment manifest.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RedisConfig:
    url: str = field(default_factory=lambda: os.environ.get("DASH_AGENT_REDIS_URL", "redis://localhost:6379/0"))
    socket_timeout: float = 2.0
    max_connections: int = 50
    cache_ttl_seconds: int = 300


@dataclass(frozen=True)
class VectorStoreConfig:
    backend: str = field(default_factory=lambda: os.environ.get("DASH_AGENT_VECTOR_STORE", "faiss"))
    faiss_index_path: str = field(default_factory=lambda: os.environ.get("DASH_AGENT_FAISS_INDEX", "/data/faiss/dash.index"))
    pinecone_index_name: str = "dash-agent-prod"
    embedding_dimension: int = 1536
    top_k: int = 20


@dataclass(frozen=True)
class OIDCConfig:
    issuer: str = field(default_factory=lambda: os.environ.get("DASH_AGENT_OIDC_ISSUER", ""))
    client_id: str = field(default_factory=lambda: os.environ.get("DASH_AGENT_OIDC_CLIENT_ID", ""))
    audience: str = "https://api.dash.dropbox.com"
    jwks_cache_ttl: int = 3600
    token_leeway_seconds: int = 30


@dataclass(frozen=True)
class AgentConfig:
    max_reasoning_steps: int = 8
    step_timeout_seconds: float = 10.0
    confidence_threshold: float = 0.72
    max_tool_calls_per_step: int = 3
    retrieval_top_k: int = 15
    context_max_tokens: int = 6000


@dataclass(frozen=True)
class ObservabilityConfig:
    otel_endpoint: str = field(default_factory=lambda: os.environ.get("DASH_AGENT_OTEL_ENDPOINT", "http://localhost:4317"))
    service_name: str = "dash-agent"
    log_level: str = field(default_factory=lambda: os.environ.get("DASH_AGENT_LOG_LEVEL", "INFO"))


@dataclass(frozen=True)
class Settings:
    redis: RedisConfig = field(default_factory=RedisConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    oidc: OIDCConfig = field(default_factory=OIDCConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)


def load_settings() -> Settings:
    return Settings()
