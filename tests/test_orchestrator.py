"""Tests for the tool orchestrator.

Covers the core execution paths: successful dispatch, timeout handling,
partial JSON recovery, and unknown tool errors. These tests were added
as part of AGENT-7 to improve coverage of failure modes observed in
production.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from dash_agent.tools.orchestrator import ToolOrchestrator, ToolRegistry, ToolResult, ToolSpec
from tests.conftest import make_slow_handler


@pytest.fixture
def registry_with_slow_tool() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(name="slow_api", description="Slow external API", input_schema={}, timeout_seconds=0.5),
        handler=make_slow_handler(delay=5.0),
    )
    return registry


class TestToolExecution:
    async def test_successful_execution(self, orchestrator: ToolOrchestrator) -> None:
        result = await orchestrator.execute("search", {"query": "quarterly revenue"})

        assert result.error is None
        assert result.tool_name == "search"
        assert result.output is not None
        assert result.latency_ms > 0

    async def test_unknown_tool_returns_error(self, orchestrator: ToolOrchestrator) -> None:
        result = await orchestrator.execute("nonexistent_tool", {})

        assert result.error is not None
        assert "Unknown tool" in result.error

    async def test_tool_timeout_returns_structured_error(
        self, registry_with_slow_tool: ToolRegistry
    ) -> None:
        orch = ToolOrchestrator(registry=registry_with_slow_tool)
        result = await orch.execute("slow_api", {}, timeout=0.1)

        assert result.error is not None
        assert "timed out" in result.error
        assert result.output is None

    async def test_tool_exception_is_caught(self) -> None:
        registry = ToolRegistry()
        failing_handler = AsyncMock(side_effect=RuntimeError("connection reset"))
        registry.register(
            ToolSpec(name="broken", description="Always fails", input_schema={}),
            handler=failing_handler,
        )
        orch = ToolOrchestrator(registry=registry)

        result = await orch.execute("broken", {})
        assert result.error is not None
        assert "connection reset" in result.error


class TestPartialJSONRecovery:
    """Regression tests for AGENT-3: orchestrator should handle partial JSON
    responses without crashing the reasoning pipeline.
    """

    async def test_truncated_json_object(self, tool_registry: ToolRegistry) -> None:
        registry = ToolRegistry()
        registry.register(
            ToolSpec(name="partial", description="Returns truncated JSON", input_schema={}),
            handler=AsyncMock(return_value='{"results": [{"title": "Report"'),
        )
        orch = ToolOrchestrator(registry=registry)

        result = await orch.execute("partial", {})
        assert result.is_partial is True
        assert result.error is None

    async def test_trailing_comma_json(self, tool_registry: ToolRegistry) -> None:
        registry = ToolRegistry()
        registry.register(
            ToolSpec(name="comma", description="Returns JSON with trailing comma", input_schema={}),
            handler=AsyncMock(return_value='{"count": 42, }'),
        )
        orch = ToolOrchestrator(registry=registry)

        result = await orch.execute("comma", {})
        assert result.output == {"count": 42}

    async def test_valid_json_not_marked_partial(self, orchestrator: ToolOrchestrator) -> None:
        result = await orchestrator.execute("search", {"query": "test"})
        assert result.is_partial is False


class TestToolRegistry:
    def test_register_and_lookup(self, tool_registry: ToolRegistry) -> None:
        spec = tool_registry.get_spec("search")
        assert spec is not None
        assert spec.timeout_seconds == 3.0

    def test_find_by_capability(self, tool_registry: ToolRegistry) -> None:
        results = tool_registry.find_by_capability("calendar")
        assert len(results) == 1
        assert results[0].name == "calendar"

    def test_list_all_tools(self, tool_registry: ToolRegistry) -> None:
        tools = tool_registry.list_tools()
        assert len(tools) == 2
