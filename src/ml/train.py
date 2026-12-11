"""Train telecom churn models and log runs + artifacts to MLflow."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.data import ALL_FEATURES, TARGET_COLUMN, generate_telecom_churn_data
from ml.pipeline import build_pipeline

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT_NAME = "telecom-churn-prediction"
DEFAULT_MODEL_NAME = "telecom-churn-classifier"


@dataclass
class TrainingResult:
    run_id: str
    model_name: str
    model_version: int
    model_type: str
    metrics: dict[str, float]
    pipeline: Pipeline


def evaluate_model(pipeline: Pipeline, x_test: Any, y_test: Any) -> dict[str, float]:
    """Compute binary classification metrics on the holdout test split."""
    y_pred = pipeline.predict(x_test)
    y_proba = pipeline.predict_proba(x_test)[:, 1]
    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    }


def train_and_log(
    model_type: str = "gradient_boosting",
    n_samples: int = 3000,
    test_size: float = 0.2,
    random_state: int = 42,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    params: dict[str, Any] | None = None,
) -> TrainingResult:
    """Train a churn model, evaluate on holdout set, and register it in MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    df = generate_telecom_churn_data(n_samples=n_samples, random_state=random_state)
    x = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline(model_type=model_type, random_state=random_state, params=params)
    pipeline.fit(x_train, y_train)
    metrics = evaluate_model(pipeline, x_test, y_test)

    with mlflow.start_run(run_name=f"train-{model_type}") as run:
        mlflow.log_params(
            {
                "model_type": model_type,
                "n_samples": n_samples,
                "test_size": test_size,
                "random_state": random_state,
                **(params or {}),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "project": "ai381-telecom-churn",
                "model_type": model_type,
                "dataset_rows": str(n_samples),
            }
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=model_name,
        )
        run_id = run.info.run_id
        version = int(model_info.registered_model_version or 1)

    return TrainingResult(
        run_id=run_id,
        model_name=model_name,
        model_version=version,
        model_type=model_type,
        metrics=metrics,
        pipeline=pipeline,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Telecom Churn model and log to MLflow.")
    parser.add_argument(
        "--model-type",
        default="gradient_boosting",
        choices=["logistic_regression", "random_forest", "gradient_boosting", "dummy"],
    )
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--export-summary", type=Path, default=None)
    args = parser.parse_args()

    result = train_and_log(
        model_type=args.model_type,
        n_samples=args.n_samples,
        random_state=args.random_state,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
    )

    summary = {
        "run_id": result.run_id,
        "model_name": result.model_name,
        "model_version": result.model_version,
        "model_type": result.model_type,
        "metrics": result.metrics,
    }
    print(json.dumps(summary, indent=2))
    if args.export_summary:
        args.export_summary.parent.mkdir(parents=True, exist_ok=True)
        args.export_summary.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

