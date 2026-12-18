"""Reproducible synthetic loan dataset generator.

Used when no public dataset CSV is present in `data/`. The generator samples
applicant attributes with realistic dependencies (age -> experience -> income,
purpose -> loan size/tenure) and draws defaults from a latent logistic model
whose drivers mirror retail-credit literature:

* affordability (EMI-to-income) is the strongest driver,
* leverage (loan-to-income) and low income add risk,
* employment stability, government/salaried jobs and secured purposes reduce risk,
* unobserved heterogeneity (noise) keeps the problem realistically imperfect.

The intercept is solved numerically so the portfolio default rate matches
`SYNTHETIC_TARGET_DEFAULT_RATE`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.risk_engine.config import (
    RANDOM_SEED,
    SYNTHETIC_ROWS,
    SYNTHETIC_TARGET_DEFAULT_RATE,
)
from app.services.risk_engine.features import EMPLOYMENT_TYPES, LOAN_PURPOSES, reference_emi

_EMPLOYMENT_P = (0.55, 0.17, 0.10, 0.13, 0.05)
_PURPOSE_P = (0.18, 0.14, 0.22, 0.31, 0.15)
_INCOME_EFFECT = {"Salaried": 0.0, "Self-Employed": 0.05, "Business Owner": 0.25, "Government": 0.10, "Other": -0.25}
_INCOME_SIGMA = {"Salaried": 0.38, "Self-Employed": 0.55, "Business Owner": 0.60, "Government": 0.30, "Other": 0.45}
_EMPLOYMENT_RISK = {"Salaried": 0.0, "Self-Employed": 0.35, "Business Owner": 0.20, "Government": -0.45, "Other": 0.55}
_PURPOSE_RISK = {"Home": -0.35, "Education": 0.05, "Vehicle": -0.05, "Personal": 0.30, "Business": 0.35}
# Loan size as a multiple of annual income: (log-mean multiple, sigma)
_PURPOSE_LTI = {"Home": (2.8, 0.35), "Education": (0.9, 0.45), "Vehicle": (0.7, 0.35), "Personal": (0.45, 0.50), "Business": (1.1, 0.50)}
_PURPOSE_TENURES = {
    "Home": ((60, 84), (0.35, 0.65)),
    "Education": ((36, 48, 60, 84), (0.25, 0.30, 0.30, 0.15)),
    "Vehicle": ((24, 36, 48, 60), (0.15, 0.35, 0.30, 0.20)),
    "Personal": ((12, 24, 36, 48), (0.25, 0.35, 0.30, 0.10)),
    "Business": ((24, 36, 48, 60, 84), (0.15, 0.25, 0.25, 0.25, 0.10)),
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _solve_intercept(linear: np.ndarray, target_rate: float) -> float:
    """Bisection for intercept b such that mean(sigmoid(b + linear)) == target_rate."""
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _sigmoid(mid + linear).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def generate_synthetic_loans(
    n_rows: int = SYNTHETIC_ROWS,
    seed: int = RANDOM_SEED,
    target_default_rate: float = SYNTHETIC_TARGET_DEFAULT_RATE,
) -> pd.DataFrame:
    """Return a DataFrame with the 7 raw applicant fields plus a binary `default` label."""
    rng = np.random.default_rng(seed)

    age = np.clip(np.round(rng.normal(34, 9, n_rows)), 21, 65).astype(int)
    employment = rng.choice(EMPLOYMENT_TYPES, size=n_rows, p=_EMPLOYMENT_P)
    max_years = np.maximum(age - 18, 0.5)
    years = np.round(max_years * rng.beta(2.0, 2.2, n_rows), 1)

    log_income = (
        np.log(42_000)
        + 0.018 * (age - 34)
        + 0.022 * np.minimum(years, 20)
        + np.array([_INCOME_EFFECT[e] for e in employment])
        + rng.normal(0, 1, n_rows) * np.array([_INCOME_SIGMA[e] for e in employment])
    )
    monthly_income = np.round(np.clip(np.exp(log_income), 12_000, 800_000), -2)

    purpose = rng.choice(LOAN_PURPOSES, size=n_rows, p=_PURPOSE_P)
    tenure = np.empty(n_rows, dtype=int)
    lti = np.empty(n_rows, dtype=float)
    for p_name in LOAN_PURPOSES:
        mask = purpose == p_name
        count = int(mask.sum())
        if not count:
            continue
        options, probs = _PURPOSE_TENURES[p_name]
        tenure[mask] = rng.choice(options, size=count, p=probs)
        mean_mult, sigma = _PURPOSE_LTI[p_name]
        lti[mask] = np.exp(np.log(mean_mult) + rng.normal(0, sigma, count))
    amount = np.round(np.clip(monthly_income * 12.0 * lti, 25_000, 20_000_000), -3)

    emi_ratio = reference_emi(amount, tenure) / monthly_income
    loan_to_income = amount / (monthly_income * 12.0)
    stability = np.clip(years / np.maximum(age - 18, 1), 0, 1.5)

    linear = (
        3.4 * (emi_ratio - 0.30)
        + 0.30 * (loan_to_income - 1.0)
        - 0.55 * (log_income - np.log(42_000))
        - 0.05 * np.minimum(years, 15)
        - 0.60 * stability
        + np.array([_EMPLOYMENT_RISK[e] for e in employment])
        + np.array([_PURPOSE_RISK[p] for p in purpose])
        + 0.035 * np.maximum(0, 27 - age)
        + 0.030 * np.maximum(0, age - 55)
        + 0.004 * (tenure - 36)
        + rng.normal(0, 0.55, n_rows)  # unobserved heterogeneity
    )
    intercept = _solve_intercept(linear, target_default_rate)
    pd_true = _sigmoid(intercept + linear)
    default = (rng.random(n_rows) < pd_true).astype(int)

    return pd.DataFrame(
        {
            "loan_purpose": purpose,
            "amount_requested": amount,
            "tenure_months": tenure,
            "monthly_income": monthly_income,
            "employment_type": employment,
            "years_employed": years,
            "age": age,
            "default": default,
        }
    )
