"""Synthetic telecom customer churn dataset generator and schema definitions."""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES: list[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "monthly_data_gb",
    "has_tech_support",
    "has_roaming_bundle",
]

CATEGORICAL_FEATURES: list[str] = [
    "contract_type",
    "internet_service",
    "payment_method",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "churn"


def generate_telecom_churn_data(n_samples: int = 3000, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic, deterministic telecom customer churn dataset.

    Models common Jordan/Gulf telecom churn drivers:
    - Month-to-month contracts churn significantly more than 1- or 2-year contracts.
    - Frequent customer support calls and high monthly bills increase churn risk.
    - Longer tenure and active tech support reduce churn risk.
    - Non-linear interaction: high monthly charges + frequent support calls sharply raises risk.
    """
    rng = np.random.default_rng(random_state)

    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=n_samples,
        p=[0.52, 0.26, 0.22],
    )
    internet_service = rng.choice(
        ["fiber", "dsl", "none"],
        size=n_samples,
        p=[0.48, 0.34, 0.18],
    )
    payment_method = rng.choice(
        ["electronic_check", "credit_card", "bank_transfer", "cash"],
        size=n_samples,
        p=[0.35, 0.28, 0.22, 0.15],
    )

    # Tenure correlates with contract type
    base_tenure = np.where(
        contract_type == "two-year",
        rng.integers(18, 73, size=n_samples),
        np.where(
            contract_type == "one-year",
            rng.integers(8, 60, size=n_samples),
            rng.integers(1, 36, size=n_samples),
        ),
    )
    tenure_months = base_tenure.astype(int)

    # Monthly charges depend on internet service
    base_charge = np.where(
        internet_service == "fiber",
        rng.uniform(45.0, 125.0, size=n_samples),
        np.where(
            internet_service == "dsl",
            rng.uniform(25.0, 75.0, size=n_samples),
            rng.uniform(12.0, 35.0, size=n_samples),
        ),
    )
    has_tech_support = rng.binomial(1, 0.38, size=n_samples)
    has_roaming_bundle = rng.binomial(1, 0.25, size=n_samples)

    monthly_charges = np.round(
        base_charge + has_tech_support * 8.0 + has_roaming_bundle * 12.0, 2
    )
    total_charges = np.round(
        monthly_charges * tenure_months * rng.uniform(0.92, 1.05, size=n_samples), 2
    )

    support_calls = rng.poisson(lam=1.8, size=n_samples).clip(0, 12)
    monthly_data_gb = np.round(
        np.where(
            internet_service == "fiber",
            rng.gamma(shape=4.0, scale=45.0, size=n_samples),
            np.where(
                internet_service == "dsl",
                rng.gamma(shape=3.0, scale=22.0, size=n_samples),
                rng.gamma(shape=1.5, scale=5.0, size=n_samples),
            ),
        ).clip(0.5, 500.0),
        1,
    )

    # Non-linear log-odds for realistic churn behavior
    logits = (
        -1.35
        + np.where(contract_type == "month-to-month", 1.35, 0.0)
        + np.where(contract_type == "two-year", -1.10, 0.0)
        + np.where(internet_service == "fiber", 0.45, 0.0)
        + np.where(payment_method == "electronic_check", 0.50, 0.0)
        + 0.018 * (monthly_charges - 60.0)
        - 0.042 * tenure_months
        + 0.42 * support_calls
        - 0.65 * has_tech_support
        - 0.20 * has_roaming_bundle
        + np.where((support_calls >= 4) & (monthly_charges > 80.0), 1.4, 0.0)
        + np.where((tenure_months <= 6) & (contract_type == "month-to-month"), 0.85, 0.0)
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logits))
    churn = (rng.uniform(0.0, 1.0, size=n_samples) < churn_prob).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_calls": support_calls,
            "monthly_data_gb": monthly_data_gb,
            "has_tech_support": has_tech_support,
            "has_roaming_bundle": has_roaming_bundle,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            TARGET_COLUMN: churn,
        }
    )

