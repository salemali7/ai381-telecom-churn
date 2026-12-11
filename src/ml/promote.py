"""MLflow Promotion Gate: promotes a candidate model only if it beats production."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from ml.data import ALL_FEATURES
from ml.train import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI

PRODUCTION_ALIAS = "production"
ARCHIVED_ALIAS = "previous-production"
DEFAULT_EXPORT_DIR = Path("models/production")


@dataclass
class PromotionDecision:
    promoted: bool
    model_name: str
    candidate_version: int
    candidate_run_id: str
    candidate_roc_auc: float
    candidate_f1: float
    previous_version: int | None
    previous_roc_auc: float | None
    min_roc_auc: float
    min_f1: float
    min_improvement: float
    reason: str


def _get_current_production(
    client: MlflowClient, model_name: str
) -> tuple[int | None, float | None]:
    """Fetch the currently promoted @production model version and its ROC-AUC."""
    try:
        mv = client.get_model_version_by_alias(model_name, PRODUCTION_ALIAS)
    except MlflowException:
        return None, None

    run = client.get_run(mv.run_id)
    roc_auc = run.data.metrics.get("roc_auc")
    return int(mv.version), float(roc_auc) if roc_auc is not None else None


def evaluate_and_promote(
    candidate_version: int | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    min_roc_auc: float = 0.78,
    min_f1: float = 0.55,
    min_improvement: float = 0.005,
    export_dir: Path | None = DEFAULT_EXPORT_DIR,
) -> PromotionDecision:
    """Evaluate a candidate model in MLflow and promote it only if it passes all gates.

    Gate rules:
    1. Candidate must meet minimum quality floors: roc_auc >= min_roc_auc and f1 >= min_f1.
    2. If a @production model already exists, candidate roc_auc must exceed
       (previous_roc_auc + min_improvement).
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise ValueError(f"No registered model versions found for '{model_name}'.")

    if candidate_version is None:
        mv = max(versions, key=lambda v: int(v.version))
        candidate_version = int(mv.version)
    else:
        mv = client.get_model_version(model_name, str(candidate_version))

    run = client.get_run(mv.run_id)
    candidate_roc_auc = float(run.data.metrics.get("roc_auc", 0.0))
    candidate_f1 = float(run.data.metrics.get("f1", 0.0))
    model_type = run.data.params.get("model_type", "unknown")

    prev_version, prev_roc_auc = _get_current_production(client, model_name)

    # Gate 1: Quality floor
    if candidate_roc_auc < min_roc_auc or candidate_f1 < min_f1:
        reason = (
            f"REJECTED: candidate v{candidate_version} failed quality floor "
            f"(roc_auc={candidate_roc_auc:.4f} < {min_roc_auc:.4f} or "
            f"f1={candidate_f1:.4f} < {min_f1:.4f})."
        )
        return PromotionDecision(
            promoted=False,
            model_name=model_name,
            candidate_version=candidate_version,
            candidate_run_id=mv.run_id,
            candidate_roc_auc=candidate_roc_auc,
            candidate_f1=candidate_f1,
            previous_version=prev_version,
            previous_roc_auc=prev_roc_auc,
            min_roc_auc=min_roc_auc,
            min_f1=min_f1,
            min_improvement=min_improvement,
            reason=reason,
        )

    # Gate 2: Improvement over existing production model
    if prev_version is not None and prev_roc_auc is not None:
        required_roc_auc = prev_roc_auc + min_improvement
        if candidate_roc_auc < required_roc_auc:
            reason = (
                f"REJECTED: candidate v{candidate_version} (roc_auc={candidate_roc_auc:.4f}) "
                f"did not beat current production v{prev_version} "
                f"(roc_auc={prev_roc_auc:.4f} + min_improvement={min_improvement:.4f} "
                f"= {required_roc_auc:.4f})."
            )
            return PromotionDecision(
                promoted=False,
                model_name=model_name,
                candidate_version=candidate_version,
                candidate_run_id=mv.run_id,
                candidate_roc_auc=candidate_roc_auc,
                candidate_f1=candidate_f1,
                previous_version=prev_version,
                previous_roc_auc=prev_roc_auc,
                min_roc_auc=min_roc_auc,
                min_f1=min_f1,
                min_improvement=min_improvement,
                reason=reason,
            )

    # Approved: update MLflow aliases
    if prev_version is not None and prev_version != candidate_version:
        client.set_registered_model_alias(model_name, ARCHIVED_ALIAS, str(prev_version))

    client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, str(candidate_version))
    client.set_model_version_tag(model_name, str(candidate_version), "promoted", "true")

    # Export production model bundle for deterministic container serving
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        model_uri = f"models:/{model_name}@{PRODUCTION_ALIAS}"
        loaded_pipeline = mlflow.sklearn.load_model(model_uri)
        joblib.dump(loaded_pipeline, export_dir / "model.joblib")

        metadata = {
            "model_name": model_name,
            "model_version": f"v{candidate_version}",
            "version_number": candidate_version,
            "model_type": model_type,
            "run_id": mv.run_id,
            "metrics": {k: round(float(v), 4) for k, v in run.data.metrics.items()},
            "features": ALL_FEATURES,
            "promoted_at": datetime.now(UTC).isoformat(),
        }
        (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    reason = (
        f"PROMOTED: candidate v{candidate_version} (roc_auc={candidate_roc_auc:.4f}, "
        f"f1={candidate_f1:.4f}) promoted to @{PRODUCTION_ALIAS}"
        + (
            f" replacing v{prev_version} (roc_auc={prev_roc_auc:.4f})."
            if prev_version is not None and prev_roc_auc is not None
            else " as initial production model."
        )
    )
    return PromotionDecision(
        promoted=True,
        model_name=model_name,
        candidate_version=candidate_version,
        candidate_run_id=mv.run_id,
        candidate_roc_auc=candidate_roc_auc,
        candidate_f1=candidate_f1,
        previous_version=prev_version,
        previous_roc_auc=prev_roc_auc,
        min_roc_auc=min_roc_auc,
        min_f1=min_f1,
        min_improvement=min_improvement,
        reason=reason,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLflow promotion gate for candidate model.")
    parser.add_argument("--candidate-version", type=int, default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--min-roc-auc", type=float, default=0.78)
    parser.add_argument("--min-f1", type=float, default=0.55)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if the candidate model is rejected.",
    )
    args = parser.parse_args()

    decision = evaluate_and_promote(
        candidate_version=args.candidate_version,
        model_name=args.model_name,
        tracking_uri=args.tracking_uri,
        min_roc_auc=args.min_roc_auc,
        min_f1=args.min_f1,
        min_improvement=args.min_improvement,
        export_dir=args.export_dir,
    )
    print(json.dumps(asdict(decision), indent=2))
    if args.strict and not decision.promoted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

