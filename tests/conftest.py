"""Shared test fixtures for the dash-agent test suite."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from dash_agent.config import AgentConfig, RedisConfig, VectorStoreConfig
from dash_agent.tools.orchestrator import ToolOrchestrator, ToolRegistry, ToolSpec


@pytest.fixture
def agent_config() -> AgentConfig:
    return AgentConfig(
        max_reasoning_steps=3,
        step_timeout_seconds=2.0,
        confidence_threshold=0.7,
    )


@pytest.fixture
def redis_config() -> RedisConfig:
    return RedisConfig(url="redis://localhost:6379/1", cache_ttl_seconds=60)


@pytest.fixture
def vector_store_config() -> VectorStoreConfig:
    return VectorStoreConfig(backend="faiss", top_k=10)


@pytest.fixture
def mock_embedding_model() -> AsyncMock:
    model = AsyncMock()
    model.embed.return_value = [0.1] * 1536
    return model


@pytest.fixture
def mock_vector_store() -> AsyncMock:
    store = AsyncMock()
    store.search.return_value = [
        {"content": "Dash is Dropbox's AI-powered search assistant.", "source": "overview.md", "score": 0.92},
        {"content": "The retrieval pipeline uses FAISS for vector similarity search.", "source": "architecture.md", "score": 0.85},
        {"content": "Enterprise SSO is handled via OIDC with support for Okta.", "source": "auth.md", "score": 0.45},
    ]
    return store


@pytest.fixture
def tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(name="search", description="Search Dropbox content", input_schema={"query": "string"}, timeout_seconds=3.0),
        handler=AsyncMock(return_value='{"results": [{"title": "Q1 Report"}]}'),
    )
    registry.register(
        ToolSpec(name="calendar", description="Query Google Calendar events", input_schema={"date": "string"}, timeout_seconds=2.0),
        handler=AsyncMock(return_value='{"events": []}'),
    )
    return registry


@pytest.fixture
def orchestrator(tool_registry: ToolRegistry) -> ToolOrchestrator:
    return ToolOrchestrator(registry=tool_registry)


def make_slow_handler(delay: float, result: Any = None) -> AsyncMock:
    """Create a tool handler that takes a specified time to respond."""
    import asyncio

    async def slow_response(args: dict) -> Any:
        await asyncio.sleep(delay)
        return result or '{"status": "ok"}'

    return AsyncMock(side_effect=slow_response)
