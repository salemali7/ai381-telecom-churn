"""Pydantic v2 request and response schemas for the Retention Agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas import CustomerFeatures, PredictionResponse


class AgentRequest(BaseModel):
    """Incoming request asking the agent for churn-grounded retention advice."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": (
                    "Customer called support 5 times about high fiber bills. "
                    "Suggest a retention offer."
                ),
                "language": "en",
                "customer": {
                    "tenure_months": 4,
                    "monthly_charges": 98.5,
                    "total_charges": 394.0,
                    "support_calls": 5,
                    "monthly_data_gb": 185.0,
                    "has_tech_support": False,
                    "has_roaming_bundle": False,
                    "contract_type": "month-to-month",
                    "internet_service": "fiber",
                    "payment_method": "electronic_check",
                },
            }
        }
    )

    query: str = Field(..., min_length=1, description="Natural-language retention question")
    customer: CustomerFeatures = Field(..., description="Subscriber features for Part 1 /predict")
    language: Literal["en", "ar", "auto"] = Field(
        default="en", description="Preferred response language"
    )


class PolicySnippet(BaseModel):
    """A retrieved snippet from the local telecom retention playbooks."""

    source: str
    title: str
    content: str
    score: float = Field(..., ge=0.0, le=1.0)


class AgentResponse(BaseModel):
    """Structured response including model prediction, policies, guardrails, and telemetry."""

    recommendation: str
    churn_prediction: PredictionResponse
    retrieved_policies: list[PolicySnippet]
    llm_invoked: bool
    pii_redacted: bool
    redacted_entities: list[str]
    guardrail_flags: list[str]
    model_used: str
    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)
    trace_id: str


class AgentHealthResponse(BaseModel):
    """Health/readiness payload for the Retention Agent."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    model: str
    ollama_reachable: bool
    churn_api_reachable: bool
    playbooks_loaded: int
    uptime_seconds: float
