"""OpenTelemetry tracing and Prometheus metrics for the Retention Agent."""

from __future__ import annotations

import logging

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Histogram

logger = logging.getLogger(__name__)

# Prometheus metrics (module-level so repeated app creation in tests stays safe)
AGENT_REQUEST_COUNT = Counter(
    "agent_requests_total",
    "Total HTTP requests handled by the Telecom Retention Agent",
    ["endpoint", "status_code"],
)
AGENT_REQUEST_LATENCY = Histogram(
    "agent_request_latency_seconds",
    "End-to-end latency of Retention Agent requests in seconds",
    ["endpoint"],
)
AGENT_LLM_TOKENS = Counter(
    "agent_llm_tokens_total",
    "Total LLM tokens consumed by the Retention Agent",
    ["type", "model"],
)
AGENT_GUARDRAIL_BLOCKS = Counter(
    "agent_guardrail_blocks_total",
    "Total guardrail interventions (blocks or redactions)",
    ["reason"],
)
AGENT_TOOL_CALLS = Counter(
    "agent_tool_calls_total",
    "Total external tool calls issued by the Retention Agent",
    ["tool", "status"],
)
AGENT_PREDICTED_CHURN_PROB = Histogram(
    "agent_predicted_churn_probability",
    "Distribution of churn probabilities returned by Part 1 /predict (drift monitoring)",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

_TRACER_INITIALIZED = False


def configure_tracing(service_name: str, otlp_endpoint: str | None = None) -> trace.Tracer:
    """Initialize OpenTelemetry TracerProvider once; export via OTLP/HTTP if configured."""
    global _TRACER_INITIALIZED
    if not _TRACER_INITIALIZED:
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        if otlp_endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )

                exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
                provider.add_span_processor(BatchSpanProcessor(exporter))
                logger.info("OTLP trace exporter enabled: %s", otlp_endpoint)
            except Exception as exc:  # pragma: no cover - defensive runtime fallback
                logger.warning("Failed to configure OTLP exporter (%s); using local spans.", exc)
        trace.set_tracer_provider(provider)
        _TRACER_INITIALIZED = True
    return trace.get_tracer(service_name)


def current_trace_id() -> str:
    """Return the active 32-char W3C hex trace ID, or zeros if no span is active."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx and ctx.is_valid:
        return f"{ctx.trace_id:032x}"
    return "0" * 32
