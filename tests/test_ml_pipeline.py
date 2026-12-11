"""Automated tests for data generation, ML pipelines, and the MLflow promotion gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.data import ALL_FEATURES, TARGET_COLUMN, generate_telecom_churn_data
from ml.pipeline import build_pipeline
from ml.promote import evaluate_and_promote
from ml.train import train_and_log


def test_synthetic_data_is_deterministic_and_complete() -> None:
    df1 = generate_telecom_churn_data(n_samples=200, random_state=7)
    df2 = generate_telecom_churn_data(n_samples=200, random_state=7)
    assert df1.equals(df2)
    assert list(df1.columns) == [*ALL_FEATURES, TARGET_COLUMN]
    assert set(df1[TARGET_COLUMN].unique()).issubset({0, 1})


def test_pipeline_supports_all_model_types() -> None:
    df = generate_telecom_churn_data(n_samples=300, random_state=42)
    x = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    for model_type in ("logistic_regression", "random_forest", "gradient_boosting", "dummy"):
        pipe = build_pipeline(model_type=model_type, random_state=42)
        pipe.fit(x, y)
        probs = pipe.predict_proba(x[:5])
        assert probs.shape == (5, 2)


def test_pipeline_rejects_unknown_model_type() -> None:
    with pytest.raises(ValueError, match="Unsupported model_type"):
        build_pipeline(model_type="xgboost_not_installed")


def test_mlflow_promotion_gate_promotes_initial_good_model(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    export_dir = tmp_path / "production"

    result = train_and_log(
        model_type="gradient_boosting",
        n_samples=800,
        random_state=42,
        tracking_uri=tracking_uri,
        experiment_name="test-exp",
        model_name="test-churn-model",
    )
    assert result.metrics["roc_auc"] >= 0.78

    decision = evaluate_and_promote(
        candidate_version=result.model_version,
        model_name="test-churn-model",
        tracking_uri=tracking_uri,
        min_roc_auc=0.75,
        min_f1=0.50,
        export_dir=export_dir,
    )
    assert decision.promoted is True
    assert (export_dir / "model.joblib").exists()
    meta = json.loads((export_dir / "metadata.json").read_text())
    assert meta["model_version"] == f"v{result.model_version}"


def test_mlflow_promotion_gate_rejects_worse_model(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    export_dir = tmp_path / "production"

    # 1. Promote a good baseline model
    good = train_and_log(
        model_type="gradient_boosting",
        n_samples=800,
        random_state=42,
        tracking_uri=tracking_uri,
        experiment_name="test-exp-reject",
        model_name="test-churn-reject",
    )
    first = evaluate_and_promote(
        candidate_version=good.model_version,
        model_name="test-churn-reject",
        tracking_uri=tracking_uri,
        min_roc_auc=0.75,
        min_f1=0.50,
        export_dir=export_dir,
    )
    assert first.promoted is True

    # 2. Train a weak dummy model and confirm the gate blocks promotion
    weak = train_and_log(
        model_type="dummy",
        n_samples=800,
        random_state=42,
        tracking_uri=tracking_uri,
        experiment_name="test-exp-reject",
        model_name="test-churn-reject",
    )
    second = evaluate_and_promote(
        candidate_version=weak.model_version,
        model_name="test-churn-reject",
        tracking_uri=tracking_uri,
        min_roc_auc=0.75,
        min_f1=0.50,
        export_dir=export_dir,
    )
    assert second.promoted is False
    assert "REJECTED" in second.reason

    # Production metadata must still point to the good model
    meta = json.loads((export_dir / "metadata.json").read_text())
    assert meta["model_version"] == f"v{good.model_version}"


def test_mlflow_promotion_gate_requires_min_improvement(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    export_dir = tmp_path / "production"

    # Promote v1
    v1 = train_and_log(
        model_type="logistic_regression",
        n_samples=800,
        random_state=42,
        tracking_uri=tracking_uri,
        experiment_name="test-exp-delta",
        model_name="test-churn-delta",
    )
    d1 = evaluate_and_promote(
        candidate_version=v1.model_version,
        model_name="test-churn-delta",
        tracking_uri=tracking_uri,
        min_roc_auc=0.75,
        min_f1=0.50,
        export_dir=export_dir,
    )
    assert d1.promoted is True

    # Identical v2 should be rejected because it doesn't exceed v1 + min_improvement
    v2 = train_and_log(
        model_type="logistic_regression",
        n_samples=800,
        random_state=42,
        tracking_uri=tracking_uri,
        experiment_name="test-exp-delta",
        model_name="test-churn-delta",
    )
    d2 = evaluate_and_promote(
        candidate_version=v2.model_version,
        model_name="test-churn-delta",
        tracking_uri=tracking_uri,
        min_roc_auc=0.75,
        min_f1=0.50,
        min_improvement=0.005,
        export_dir=export_dir,
    )
    assert d2.promoted is False
    assert "did not beat current production" in d2.reason

