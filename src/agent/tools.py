"""External tool client wrapping the Part 1 Telecom Churn /predict endpoint."""

from __future__ import annotations

import logging

import httpx
from opentelemetry import trace

from agent.telemetry import AGENT_PREDICTED_CHURN_PROB, AGENT_TOOL_CALLS
from app.schemas import CustomerFeatures, PredictionResponse

logger = logging.getLogger(__name__)


class ToolCallError(Exception):
    """Raised when a required agent tool call fails after retries."""


class ChurnPredictTool:
    """Calls the Part 1 FastAPI /predict service to obtain churn risk & factors."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 10.0,
        max_retries: int = 1,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._transport = transport

    async def predict(self, customer: CustomerFeatures) -> PredictionResponse:
        """Invoke POST /predict and emit tracing + Prometheus metrics."""
        tracer = trace.get_tracer("telecom-retention-agent")
        url = f"{self.base_url}/predict"
        payload = customer.model_dump()

        with tracer.start_as_current_span("tool.predict_churn") as span:
            span.set_attribute("http.url", url)
            span.set_attribute("customer.contract_type", customer.contract_type)
            span.set_attribute("customer.internet_service", customer.internet_service)

            last_error: Exception | None = None
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                for attempt in range(self.max_retries + 1):
                    try:
                        response = await client.post(url, json=payload)
                        if response.status_code >= 500 and attempt < self.max_retries:
                            logger.warning(
                                "Churn API returned %s on attempt %d; retrying.",
                                response.status_code,
                                attempt + 1,
                            )
                            continue
                        response.raise_for_status()
                        prediction = PredictionResponse.model_validate(response.json())
                        AGENT_TOOL_CALLS.labels(tool="predict", status="success").inc()
                        AGENT_PREDICTED_CHURN_PROB.observe(prediction.churn_probability)
                        span.set_attribute("churn.probability", prediction.churn_probability)
                        span.set_attribute("churn.risk_tier", prediction.risk_tier)
                        span.set_attribute("churn.model_version", prediction.model_version)
                        return prediction
                    except (httpx.HTTPError, ValueError) as exc:
                        last_error = exc
                        if attempt < self.max_retries:
                            continue

            AGENT_TOOL_CALLS.labels(tool="predict", status="error").inc()
            span.set_attribute("error", True)
            raise ToolCallError(f"Part 1 /predict tool call failed: {last_error}") from last_error

    async def is_ready(self) -> bool:
        """Check whether the Part 1 Churn API /ready endpoint returns HTTP 200."""
        url = f"{self.base_url}/ready"
        try:
            async with httpx.AsyncClient(
                timeout=3.0,
                transport=self._transport,
            ) as client:
                response = await client.get(url)
                return response.status_code == 200
        except httpx.HTTPError:
            return False
