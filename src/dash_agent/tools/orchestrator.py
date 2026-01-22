"""Tool orchestrator for the Dash agent.

The orchestrator manages the lifecycle of tool calls during reasoning:
registration, capability matching, dispatch, timeout enforcement, and
result parsing. Tools are external services (search, calendar, file
preview, etc.) that the agent can invoke to gather information.

Architecture notes:
- Each tool is registered with a schema describing its inputs, outputs, and
  estimated latency. The orchestrator uses these schemas to validate calls
  and enforce per-tool timeout budgets.
- Tool results are expected as JSON. If parsing fails, the raw string is
  returned to the reasoning pipeline as-is.
- Execution is sandboxed via asyncio tasks with hard timeouts. If a tool
  exceeds its timeout, the task is cancelled and a structured error is
  returned to the reasoning pipeline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    timeout_seconds: float = 5.0
    max_retries: int = 1


@dataclass
class ToolResult:
    tool_name: str
    output: Any
    latency_ms: float
    is_partial: bool = False
    error: str | None = None


class ToolRegistry:
    """Registry of available tools and their capability schemas.

    Tools self-register at startup. The registry supports lookup by name
    and capability-based matching (e.g., "find a tool that can search
    Confluence").
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._handlers: dict[str, Any] = {}

    def register(self, spec: ToolSpec, handler: Any) -> None:
        self._tools[spec.name] = spec
        self._handlers[spec.name] = handler
        logger.info("tool_registered", extra={"tool": spec.name})

    def get_spec(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def get_handler(self, name: str) -> Any | None:
        return self._handlers.get(name)

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def find_by_capability(self, capability: str) -> list[ToolSpec]:
        keyword = capability.lower()
        return [
            spec for spec in self._tools.values()
            if keyword in spec.description.lower() or keyword in spec.name.lower()
        ]


class ToolOrchestrator:
    """Dispatches tool calls with timeout enforcement and result parsing.

    The orchestrator wraps each tool invocation in an asyncio task with a
    hard timeout derived from the tool's spec. If the tool exceeds its
    budget, the task is cancelled and a timeout error is surfaced to the
    reasoning pipeline as a structured ToolResult.
    """

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry
        self._in_flight: dict[str, asyncio.Task[Any]] = {}

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        timeout: float | None = None,
    ) -> ToolResult:
        spec = self._registry.get_spec(tool_name)
        if spec is None:
            return ToolResult(
                tool_name=tool_name,
                output=None,
                latency_ms=0,
                error=f"Unknown tool: {tool_name}",
            )

        handler = self._registry.get_handler(tool_name)
        effective_timeout = timeout or spec.timeout_seconds
        start = time.monotonic()

        for attempt in range(spec.max_retries + 1):
            try:
                task = asyncio.create_task(handler(arguments))
                self._in_flight[tool_name] = task
                raw_result = await asyncio.wait_for(task, timeout=effective_timeout)
                latency = (time.monotonic() - start) * 1000

                parsed = self._parse_result(raw_result)
                return ToolResult(
                    tool_name=tool_name,
                    output=parsed,
                    latency_ms=latency,
                )

            except asyncio.TimeoutError:
                latency = (time.monotonic() - start) * 1000
                logger.warning(
                    "tool_timeout",
                    extra={"tool": tool_name, "attempt": attempt, "timeout": effective_timeout},
                )
                if attempt == spec.max_retries:
                    return ToolResult(
                        tool_name=tool_name,
                        output=None,
                        latency_ms=latency,
                        error=f"Tool timed out after {effective_timeout}s",
                    )

            except Exception as exc:
                latency = (time.monotonic() - start) * 1000
                logger.exception("tool_execution_error", extra={"tool": tool_name})
                return ToolResult(
                    tool_name=tool_name,
                    output=None,
                    latency_ms=latency,
                    error=str(exc),
                )

            finally:
                self._in_flight.pop(tool_name, None)

        return ToolResult(tool_name=tool_name, output=None, latency_ms=0, error="Unreachable")

    def _parse_result(self, raw: Any) -> Any:
        """Parse a tool result as JSON, falling back to raw string."""
        if isinstance(raw, (dict, list)):
            return raw
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
        return raw

    async def cancel_in_flight(self, tool_name: str) -> bool:
        task = self._in_flight.get(tool_name)
        if task and not task.done():
            task.cancel()
            return True
        return False
