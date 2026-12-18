"""Central, tunable configuration for Feature 2 (risk model, pricing, anomaly checks).

Every rate, threshold and path lives here so pricing policy can be tuned without
touching model or API code. Values can be overridden through environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent.parent


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


# ---------------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------------
ARTIFACT_DIR = Path(os.getenv("RISK_MODEL_DIR", str(PACKAGE_DIR / "artifacts")))
MODEL_FILENAME = "risk_model.joblib"
METADATA_FILENAME = "metadata.json"
METRICS_FILENAME = "metrics.json"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_FILENAME = "loan_dataset.csv"

# Train automatically at startup when no artifact exists (keeps fresh clones working).
AUTO_TRAIN_IF_MISSING = os.getenv("RISK_AUTO_TRAIN", "true").lower() == "true"

RANDOM_SEED = 42
SYNTHETIC_ROWS = 8000
SYNTHETIC_TARGET_DEFAULT_RATE = 0.18
TEST_SIZE = 0.25

# Reference rate used only for the *engineered* EMI-to-income feature so the
# model input never depends on the price it is about to produce (no circularity).
FEATURE_REFERENCE_RATE = 11.0

# Number of SHAP drivers returned per applicant.
TOP_K_DRIVERS = 5

# ---------------------------------------------------------------------------
# Pricing policy
# ---------------------------------------------------------------------------
BASE_RATE = _env_float("PRICING_BASE_RATE", 8.50)


@dataclass(frozen=True)
class RiskBandRule:
    """PD upper bound (exclusive) and the annual risk premium for one band."""

    key: str
    label: str
    pd_upper_exclusive: float
    risk_premium: float


RISK_BANDS: tuple[RiskBandRule, ...] = (
    RiskBandRule("low", "Low", 0.15, _env_float("PRICING_PREMIUM_LOW", 0.50)),
    RiskBandRule("medium", "Medium", 0.30, _env_float("PRICING_PREMIUM_MEDIUM", 2.25)),
    RiskBandRule("high", "High", 0.50, _env_float("PRICING_PREMIUM_HIGH", 4.75)),
    RiskBandRule("very_high", "Very High", math.inf, _env_float("PRICING_PREMIUM_VERY_HIGH", 7.50)),
)

# (max tenure in months inclusive, adjustment). The final entry catches everything above.
TENURE_ADJUSTMENTS: tuple[tuple[float, float], ...] = (
    (24, 0.00),
    (60, 0.50),
    (math.inf, 1.00),
)

# Bands that are flagged for extra officer scrutiny.
SCRUTINY_BANDS = ("very_high",)

# ---------------------------------------------------------------------------
# Anomaly checks (advisory signals for the officer; never auto-reject)
# ---------------------------------------------------------------------------
ANOMALY_EMI_TO_INCOME_MEDIUM = 0.45
ANOMALY_EMI_TO_INCOME_HIGH = 0.60
ANOMALY_LTI_LIMITS = {"Home": 8.0, "default": 4.0}  # loan amount / annual income
ANOMALY_MAX_AGE_AT_MATURITY = 70
ANOMALY_MIN_WORKING_AGE = 16
ANOMALY_SHORT_EMPLOYMENT_YEARS = 1.0
ANOMALY_SHORT_EMPLOYMENT_INCOME_MULTIPLE = 12.0
ANOMALY_INCOME_PERCENTILES = (0.5, 99.5)
ISOLATION_CONTAMINATION = 0.03

# Advisory recommendation labels shown to officers.
RECOMMENDATIONS = {
    "approve": "Approve recommended",
    "review": "Manual review advised",
    "decline": "Decline recommended",
}
