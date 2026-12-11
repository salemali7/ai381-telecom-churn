"""Model artifact loader and prediction helper."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.schemas import CustomerFeatures
from ml.data import ALL_FEATURES

logger = logging.getLogger(__name__)


def classify_risk_tier(probability: float) -> str:
    if probability >= 0.70:
        return "high"
    if probability >= 0.40:
        return "medium"
    return "low"


def identify_risk_factors(customer: CustomerFeatures) -> list[str]:
    """Identify transparent business-level churn drivers for downstream retention workflows."""
    factors: list[str] = []
    if customer.contract_type == "month-to-month":
        factors.append("month-to-month contract")
    if customer.support_calls >= 3:
        factors.append(f"elevated support calls ({customer.support_calls})")
    if customer.monthly_charges >= 80.0:
        factors.append(f"high monthly charges ({customer.monthly_charges:.2f})")
    if customer.tenure_months <= 6:
        factors.append(f"short tenure ({customer.tenure_months} months)")
    if not customer.has_tech_support and customer.internet_service == "fiber":
        factors.append("fiber plan without tech support")
    if customer.payment_method == "electronic_check":
        factors.append("electronic check payment method")
    return factors or ["no major churn risk indicators"]


class ModelService:
    """Manages loading the promoted scikit-learn pipeline and running inference."""

    def __init__(self, model_dir: Path, churn_threshold: float = 0.50) -> None:
        self.model_dir = model_dir
        self.churn_threshold = churn_threshold
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unloaded"))

    def load(self) -> bool:
        """Load model.joblib and metadata.json from model_dir."""
        model_path = self.model_dir / "model.joblib"
        meta_path = self.model_dir / "metadata.json"

        if not model_path.exists():
            logger.warning("Production model not found at %s", model_path)
            self.pipeline = None
            self.metadata = {}
            return False

        self.pipeline = joblib.load(model_path)
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text())
        else:
            self.metadata = {
                "model_name": "telecom-churn-classifier",
                "model_version": "v0-local",
                "model_type": type(self.pipeline).__name__,
                "metrics": {},
            }

        logger.info(
            "Loaded model %s (%s) from %s",
            self.metadata.get("model_name"),
            self.model_version,
            model_path,
        )
        return True

    def _to_dataframe(self, customers: list[CustomerFeatures]) -> pd.DataFrame:
        rows = []
        for c in customers:
            row = c.model_dump()
            row["has_tech_support"] = int(row["has_tech_support"])
            row["has_roaming_bundle"] = int(row["has_roaming_bundle"])
            rows.append(row)
        return pd.DataFrame(rows)[ALL_FEATURES]

    def predict_proba(self, customers: list[CustomerFeatures]) -> list[float]:
        if self.pipeline is None:
            raise RuntimeError("Model is not loaded.")
        df = self._to_dataframe(customers)
        probs = self.pipeline.predict_proba(df)[:, 1]
        return [round(float(p), 4) for p in probs]

