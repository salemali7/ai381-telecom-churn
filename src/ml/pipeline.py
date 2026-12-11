"""Scikit-learn preprocessing and model pipeline builders."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numeric scaling and categorical one-hot encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_pipeline(
    model_type: str = "gradient_boosting",
    random_state: int = 42,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Build an end-to-end preprocessing + classification Pipeline."""
    extra = params or {}

    if model_type == "logistic_regression":
        clf = LogisticRegression(
            C=float(extra.get("C", 1.0)),
            max_iter=int(extra.get("max_iter", 500)),
            class_weight="balanced",
            random_state=random_state,
        )
    elif model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=int(extra.get("n_estimators", 150)),
            max_depth=extra.get("max_depth", 10),
            min_samples_leaf=int(extra.get("min_samples_leaf", 4)),
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "gradient_boosting":
        clf = HistGradientBoostingClassifier(
            max_iter=int(extra.get("max_iter", 150)),
            learning_rate=float(extra.get("learning_rate", 0.06)),
            max_depth=extra.get("max_depth", 6),
            l2_regularization=float(extra.get("l2_regularization", 0.5)),
            random_state=random_state,
        )
    elif model_type == "dummy":
        clf = DummyClassifier(strategy="most_frequent")
    else:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. "
            "Choose from: logistic_regression, random_forest, gradient_boosting, dummy."
        )

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ]
    )

