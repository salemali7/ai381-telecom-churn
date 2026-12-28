"""FastAPI entry point for the Telecom Retention Agent (AI381 Part 2 · Group 27)."""

from __future__ import annotations

import logging
import time

import httpx
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from agent.config import AgentSettings, agent_settings
from agent.guardrails import GuardrailError, run_input_guardrails
from agent.llm_client import LLMClientError, OllamaClient
from agent.rag import PlaybookRetriever
from agent.schemas import AgentHealthResponse, AgentRequest, AgentResponse, PolicySnippet
from agent.telemetry import (
    AGENT_GUARDRAIL_BLOCKS,
    AGENT_REQUEST_COUNT,
    AGENT_REQUEST_LATENCY,
    configure_tracing,
    current_trace_id,
)
from agent.tools import ChurnPredictTool, ToolCallError
from app.schemas import PredictionResponse

logging.basicConfig(
    level=agent_settings.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a concise, policy-grounded telecom customer retention specialist. "
    "Use ONLY the provided churn prediction metrics and retention playbook policies. "
    "Never invent discounts outside the policies. Never echo personal data. "
    "Respond clearly in the requested language (English or Arabic)."
)


def _build_user_prompt(
    query: str,
    prediction: PredictionResponse,
    policies: list[PolicySnippet],
    language: str,
) -> str:
    policy_block = "\n".join(f"- [{p.title}]: {p.content}" for p in policies) or "- None matched."
    factors = ", ".join(prediction.risk_factors) or "None identified"
    lang_hint = (
        "Arabic" if language == "ar" else "English" if language == "en" else "query language"
    )
    return (
        f"Customer Request: {query}\n"
        f"Preferred Language: {lang_hint}\n\n"
        f"Part 1 Churn Model Output:\n"
        f"- churn_probability: {prediction.churn_probability:.4f}\n"
        f"- risk_tier: {prediction.risk_tier}\n"
        f"- risk_factors: {factors}\n"
        f"- model_version: {prediction.model_version}\n\n"
        f"Retrieved Retention Policies:\n{policy_block}\n\n"
        "Provide a clear 2-3 sentence retention recommendation citing the matching policy."
    )


def _low_risk_policy_fallback(prediction: PredictionResponse) -> str:
    return (
        f"Low churn risk ({prediction.churn_probability:.1%}). "
        "No LLM call required under high-risk-only FinOps policy: "
        "keep subscriber on standard satisfaction check-in and loyalty program."
    )


def create_agent_app(
    cfg: AgentSettings | None = None,
    *,
    predict_transport: httpx.AsyncBaseTransport | None = None,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create the Retention Agent FastAPI app with optional test transports."""
    settings = cfg or agent_settings
    start_time = time.monotonic()
    tracer = configure_tracing(settings.otel_service_name, settings.otel_exporter_endpoint)

    retriever = PlaybookRetriever(settings.playbooks_dir)
    predict_tool = ChurnPredictTool(
        base_url=settings.churn_api_url,
        timeout_seconds=settings.request_timeout_seconds,
        transport=predict_transport,
    )
    llm_client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        max_output_tokens=settings.max_output_tokens,
        temperature=settings.temperature,
        timeout_seconds=settings.request_timeout_seconds,
        transport=ollama_transport,
    )

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Tool-calling & RAG telecom retention agent powered by Ollama and the "
            "Part 1 /predict model (AI381 Project Part 2 · Group 27)."
        ),
    )
    app.state.settings = settings
    app.state.retriever = retriever
    app.state.predict_tool = predict_tool
    app.state.llm_client = llm_client
    app.state.tracer = tracer
    app.state.start_time = start_time

    @app.middleware("http")
    async def track_requests(request: Request, call_next) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        path = request.url.path
        AGENT_REQUEST_COUNT.labels(endpoint=path, status_code=str(response.status_code)).inc()
        AGENT_REQUEST_LATENCY.labels(endpoint=path).observe(elapsed)
        return response

    @app.get("/", tags=["meta"])
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "model": settings.ollama_model,
            "docs": "/docs",
            "health": "/health",
            "ready": "/ready",
            "advise": "/advise",
            "metrics": "/metrics",
        }

    @app.get("/health", response_model=AgentHealthResponse, tags=["operations"])
    async def health() -> AgentHealthResponse:
        ollama_ok = await llm_client.is_ready()
        churn_ok = await predict_tool.is_ready()
        return AgentHealthResponse(
            status="ok",
            service=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
            model=settings.ollama_model,
            ollama_reachable=ollama_ok,
            churn_api_reachable=churn_ok,
            playbooks_loaded=retriever.chunk_count,
            uptime_seconds=round(time.monotonic() - start_time, 2),
        )

    @app.get("/ready", response_model=AgentHealthResponse, tags=["operations"])
    async def ready() -> Response:
        ollama_ok = await llm_client.is_ready()
        churn_ok = await predict_tool.is_ready()
        all_ok = ollama_ok and churn_ok and retriever.chunk_count > 0
        payload = AgentHealthResponse(
            status="ok" if all_ok else "degraded",
            service=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
            model=settings.ollama_model,
            ollama_reachable=ollama_ok,
            churn_api_reachable=churn_ok,
            playbooks_loaded=retriever.chunk_count,
            uptime_seconds=round(time.monotonic() - start_time, 2),
        )
        code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content=payload.model_dump())

    @app.get("/metrics", tags=["operations"])
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/advise", response_model=AgentResponse, tags=["agent"])
    async def advise(request: AgentRequest) -> AgentResponse:
        started = time.perf_counter()
        with tracer.start_as_current_span("agent.advise") as root_span:
            root_span.set_attribute("agent.language", request.language)
            trace_id = current_trace_id()

            # 1. Input guardrails (length limits, prompt injection, PII redaction)
            with tracer.start_as_current_span("agent.guardrails") as guard_span:
                try:
                    guard = run_input_guardrails(
                        request.query,
                        max_chars=settings.max_input_chars,
                        max_tokens=settings.max_input_tokens,
                    )
                except GuardrailError as exc:
                    AGENT_GUARDRAIL_BLOCKS.labels(reason=exc.code).inc()
                    guard_span.set_attribute("guardrail.blocked", True)
                    guard_span.set_attribute("guardrail.reason", exc.code)
                    raise HTTPException(
                        status_code=exc.status_code,
                        detail={"error": exc.code, "message": exc.message, "trace_id": trace_id},
                    ) from exc

                if guard.pii_redacted:
                    AGENT_GUARDRAIL_BLOCKS.labels(reason="pii").inc()
                    guard_span.set_attribute("guardrail.pii_redacted", True)
                    guard_span.set_attribute(
                        "guardrail.pii_entities", ",".join(guard.redacted_entities)
                    )

            # 2. Call Part 1 /predict model as a tool
            try:
                prediction = await predict_tool.predict(request.customer)
            except ToolCallError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={"error": "tool_unavailable", "message": str(exc), "trace_id": trace_id},
                ) from exc

            # 3. Retrieve relevant telecom retention playbook policies (RAG)
            # Weight the sanitized user query higher than structured metadata tags so
            # risk_factors/contract labels don't drown out explicit customer intent.
            rag_query = " ".join(
                [
                    guard.sanitized_text,
                    guard.sanitized_text,
                    request.customer.internet_service,
                    request.customer.contract_type,
                    request.customer.payment_method,
                ]
            )
            policies = retriever.retrieve(rag_query, top_k=settings.rag_top_k)

            # 4. Optional FinOps gate: skip LLM for low-risk subscribers
            if settings.high_risk_only_llm and prediction.risk_tier == "low":
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                root_span.set_attribute("agent.llm_invoked", False)
                return AgentResponse(
                    recommendation=_low_risk_policy_fallback(prediction),
                    churn_prediction=prediction,
                    retrieved_policies=policies,
                    llm_invoked=False,
                    pii_redacted=guard.pii_redacted,
                    redacted_entities=guard.redacted_entities,
                    guardrail_flags=guard.flags,
                    model_used="policy-rule-skip",
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=elapsed_ms,
                    trace_id=trace_id,
                )

            # 5. Invoke Ollama LLM for policy-grounded advice
            user_prompt = _build_user_prompt(
                query=guard.sanitized_text,
                prediction=prediction,
                policies=policies,
                language=request.language,
            )
            try:
                llm_result = await llm_client.chat(_SYSTEM_PROMPT, user_prompt)
            except LLMClientError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={"error": "llm_unavailable", "message": str(exc), "trace_id": trace_id},
                ) from exc

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            root_span.set_attribute("agent.llm_invoked", True)
            root_span.set_attribute("agent.latency_ms", elapsed_ms)

            return AgentResponse(
                recommendation=llm_result.content,
                churn_prediction=prediction,
                retrieved_policies=policies,
                llm_invoked=True,
                pii_redacted=guard.pii_redacted,
                redacted_entities=guard.redacted_entities,
                guardrail_flags=guard.flags,
                model_used=llm_result.model,
                prompt_tokens=llm_result.prompt_tokens,
                completion_tokens=llm_result.completion_tokens,
                latency_ms=elapsed_ms,
                trace_id=trace_id,
            )

    return app


app = create_agent_app()
