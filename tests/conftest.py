"""Shared pytest fixtures for API and ML tests."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from ml.data import ALL_FEATURES, TARGET_COLUMN, generate_telecom_churn_data
from ml.pipeline import build_pipeline


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a fast model once per test session and export it to a temp directory."""
    model_dir = tmp_path_factory.mktemp("production_model")
    df = generate_telecom_churn_data(n_samples=600, random_state=42)
    pipeline = build_pipeline("gradient_boosting", random_state=42)
    pipeline.fit(df[ALL_FEATURES], df[TARGET_COLUMN])

    joblib.dump(pipeline, model_dir / "model.joblib")
    metadata = {
        "model_name": "telecom-churn-classifier",
        "model_version": "v1-test",
        "model_type": "gradient_boosting",
        "run_id": "test-run-001",
        "metrics": {"roc_auc": 0.88, "f1": 0.72, "accuracy": 0.81},
        "promoted_at": "2026-12-11T00:00:00+00:00",
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata))
    return model_dir


@pytest.fixture()
def client(trained_model_dir: Path) -> Iterator[TestClient]:
    cfg = Settings(model_dir=trained_model_dir, environment="test")
    app = create_app(cfg)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def unloaded_client(tmp_path: Path) -> Iterator[TestClient]:
    cfg = Settings(model_dir=tmp_path / "missing_model", environment="test")
    app = create_app(cfg)
    with TestClient(app) as test_client:
        yield test_client

