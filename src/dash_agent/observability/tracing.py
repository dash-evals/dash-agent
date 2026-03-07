"""OpenTelemetry tracing for the Dash agent.

Provides instrumentation for the reasoning pipeline, tool orchestration,
and context retrieval paths. Each major operation creates a span with
structured attributes so we can track latency, error rates, and
decision paths in Honeycomb.

Trace hierarchy:
  agent.query (root span)
  ├── retrieval.context
  │   ├── retrieval.embed
  │   ├── retrieval.search
  │   └── retrieval.cache_check
  ├── reasoning.pipeline
  │   ├── reasoning.step[0]
  │   │   └── tools.execute (if tool call)
  │   ├── reasoning.step[1]
  │   └── ...
  └── reasoning.confidence_score

Added as part of AGENT-5 to give visibility into production reasoning
behavior. Before this, debugging slow queries required manual log
correlation across services.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import StatusCode

from dash_agent.config import ObservabilityConfig

logger = logging.getLogger(__name__)

_tracer: trace.Tracer | None = None


def init_tracing(config: ObservabilityConfig) -> trace.Tracer:
    """Initialize the OpenTelemetry tracer provider and return a tracer.

    Should be called once at application startup. Configures OTLP export
    to the collector endpoint specified in the service configuration.
    """
    global _tracer

    resource = Resource.create({
        "service.name": config.service_name,
        "service.version": "0.9.0",
        "deployment.environment": "production",
    })

    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=config.otel_endpoint, insecure=True)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    _tracer = trace.get_tracer(config.service_name)
    logger.info("tracing_initialized", extra={"endpoint": config.otel_endpoint})
    return _tracer


def get_tracer() -> trace.Tracer:
    if _tracer is None:
        return trace.get_tracer("dash-agent")
    return _tracer


def traced(
    span_name: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Callable:
    """Decorator that wraps an async function in an OpenTelemetry span.

    Usage:
        @traced("retrieval.context")
        async def retrieve_context(query: str) -> RetrievalResult:
            ...

    The span records the function's execution time and any exceptions.
    Additional attributes can be set dynamically via span.set_attribute()
    inside the function body.
    """
    def decorator(func: Callable) -> Callable:
        name = span_name or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = get_tracer()
            with tracer.start_as_current_span(name) as span:
                if attributes:
                    for k, v in attributes.items():
                        span.set_attribute(k, v)
                try:
                    result = await func(*args, **kwargs)
                    span.set_status(StatusCode.OK)
                    return result
                except Exception as exc:
                    span.set_status(StatusCode.ERROR, str(exc))
                    span.record_exception(exc)
                    raise

        return wrapper
    return decorator


def record_reasoning_step(
    step_index: int,
    confidence: float,
    has_tool_call: bool,
    latency_ms: float,
) -> None:
    """Record attributes on the current span for a reasoning step.

    Called by the reasoning pipeline after each iteration to attach
    structured data to the trace. This lets us query Honeycomb for
    patterns like "show me queries where confidence dropped between
    steps" or "which tool calls are slowest".
    """
    span = trace.get_current_span()
    span.set_attribute(f"reasoning.step.{step_index}.confidence", confidence)
    span.set_attribute(f"reasoning.step.{step_index}.has_tool_call", has_tool_call)
    span.set_attribute(f"reasoning.step.{step_index}.latency_ms", latency_ms)
