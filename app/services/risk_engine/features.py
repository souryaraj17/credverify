"""Feature engineering shared by training and inference (single source of truth).

The raw inputs are exactly the seven applicant fields CredVerify already collects.
Engineered ratios are computed here so the training pipeline and the live
predictor can never drift apart.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from app.services.risk_engine.config import FEATURE_REFERENCE_RATE

RAW_FIELDS = (
    "loan_purpose",
    "amount_requested",
    "tenure_months",
    "monthly_income",
    "employment_type",
    "years_employed",
    "age",
)

NUMERIC_FEATURES = [
    "log_monthly_income",
    "log_amount",
    "loan_to_income",
    "emi_to_income",
    "tenure_months",
    "years_employed",
    "age",
    "employment_stability",
]
CATEGORICAL_FEATURES = ["employment_type", "loan_purpose"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EMPLOYMENT_TYPES = ("Salaried", "Self-Employed", "Business Owner", "Government", "Other")
LOAN_PURPOSES = ("Home", "Education", "Vehicle", "Personal", "Business")

# (phrase when value is above typical, phrase when below typical)
FEATURE_PHRASES: dict[str, tuple[str, str]] = {
    "log_monthly_income": ("High monthly income", "Low monthly income"),
    "log_amount": ("Large loan amount", "Small loan amount"),
    "loan_to_income": ("High loan-to-income ratio", "Low loan-to-income ratio"),
    "emi_to_income": ("High debt-to-income (EMI burden)", "Low debt-to-income (EMI burden)"),
    "tenure_months": ("Long repayment tenure", "Short repayment tenure"),
    "years_employed": ("Long employment history", "Short employment history"),
    "age": ("Older applicant age", "Young applicant age"),
    "employment_stability": ("Strong career continuity", "Limited career continuity"),
}


def reference_emi(amount: Any, tenure_months: Any, annual_rate: float = FEATURE_REFERENCE_RATE):
    """Vectorised reducing-balance EMI used only as an engineered feature."""
    r = annual_rate / 1200.0
    n = np.asarray(tenure_months, dtype=float)
    p = np.asarray(amount, dtype=float)
    factor = np.power(1.0 + r, n)
    return p * r * factor / (factor - 1.0)


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the model feature frame from raw applicant columns."""
    df = pd.DataFrame(index=raw.index)
    income = raw["monthly_income"].astype(float).clip(lower=1.0)
    amount = raw["amount_requested"].astype(float).clip(lower=1.0)
    tenure = raw["tenure_months"].astype(float)
    age = raw["age"].astype(float)
    years = raw["years_employed"].astype(float)

    df["log_monthly_income"] = np.log(income)
    df["log_amount"] = np.log(amount)
    df["loan_to_income"] = amount / (income * 12.0)
    df["emi_to_income"] = reference_emi(amount, tenure) / income
    df["tenure_months"] = tenure
    df["years_employed"] = years
    df["age"] = age
    df["employment_stability"] = (years / (age - 18.0).clip(lower=1.0)).clip(upper=1.5)
    df["employment_type"] = raw["employment_type"].astype("object")
    df["loan_purpose"] = raw["loan_purpose"].astype("object")
    return df[MODEL_FEATURES]


def application_to_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """Convert one applicant mapping (or ORM-derived dict) into a raw one-row frame."""
    missing = [f for f in RAW_FIELDS if data.get(f) is None]
    if missing:
        raise ValueError(f"Missing applicant fields for risk scoring: {', '.join(missing)}")
    return pd.DataFrame([{field: data[field] for field in RAW_FIELDS}])


def describe_value(feature: str, raw_row: Mapping[str, Any], engineered_row: Mapping[str, Any]) -> str:
    """Short human-readable value text for a driver."""
    if feature == "log_monthly_income":
        return f"\u20b9{float(raw_row['monthly_income']):,.0f}/month"
    if feature == "log_amount":
        return f"\u20b9{float(raw_row['amount_requested']):,.0f}"
    if feature == "loan_to_income":
        return f"{engineered_row['loan_to_income']:.1f}\u00d7 annual income"
    if feature == "emi_to_income":
        return f"{engineered_row['emi_to_income'] * 100:.0f}% of monthly income"
    if feature == "tenure_months":
        return f"{int(raw_row['tenure_months'])} months"
    if feature == "years_employed":
        return f"{float(raw_row['years_employed']):g} yrs"
    if feature == "age":
        return f"{int(raw_row['age'])} yrs"
    if feature == "employment_stability":
        return f"{min(engineered_row['employment_stability'], 1.0) * 100:.0f}% of working years employed"
    if feature in raw_row:
        return str(raw_row[feature])
    return ""
