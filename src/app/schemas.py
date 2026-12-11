"""Pydantic request and response schemas for the Telecom Churn API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Input features describing a single telecom subscriber."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
            }
        }
    )

    tenure_months: int = Field(..., ge=0, le=120, description="Months with the carrier")
    monthly_charges: float = Field(..., gt=0, le=1000.0, description="Monthly bill amount")
    total_charges: float = Field(..., ge=0.0, le=200000.0, description="Cumulative billed amount")
    support_calls: int = Field(..., ge=0, le=50, description="Support calls in last 90 days")
    monthly_data_gb: float = Field(..., ge=0.0, le=5000.0, description="Monthly data usage in GB")
    has_tech_support: bool = Field(default=False, description="Subscribed to tech support add-on")
    has_roaming_bundle: bool = Field(default=False, description="Subscribed to roaming add-on")
    contract_type: Literal["month-to-month", "one-year", "two-year"] = Field(
        ..., description="Active contract tier"
    )
    internet_service: Literal["fiber", "dsl", "none"] = Field(
        ..., description="Internet service type"
    )
    payment_method: Literal["electronic_check", "credit_card", "bank_transfer", "cash"] = Field(
        ..., description="Primary billing payment method"
    )


class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: bool
    risk_tier: Literal["low", "medium", "high"]
    risk_factors: list[str]
    model_version: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    count: int
    model_version: str
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    model_loaded: bool
    model_version: str | None
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    model_type: str
    run_id: str | None = None
    metrics: dict[str, float]
    promoted_at: str | None = None
    churn_threshold: float

