"""Extension hooks for future AI-ML, document forensics, pricing, and SLA modules.

Each function below is intentionally stubbed for the base build and called at the
exact integration point in the loan submission and officer queue workflows.
"""

from typing import Any, Optional

from app.config import settings
from app.models import Application


def check_documents(application_id: int) -> dict[str, Any]:
    """Future module: Document tampering detection (metadata, ELA, PDF font & OCR checks).

    Will inspect all files saved for `application_id`, compute a composite tamper score
    in [0.0, 1.0], and return verification alerts/reasons for officer review.
    """
    _ = application_id
    return {"tamper_score": None}


def score_risk(application_data: dict[str, Any]) -> dict[str, Any]:
    """Future module: Explainable ML credit-risk model (XGBoost/Random Forest + SHAP).

    Will predict probability of default from verified applicant financials and return
    a risk score plus top SHAP feature attributions.
    """
    _ = application_data
    return {"risk_score": None, "reasons": []}


def get_interest_rate(risk_score: Optional[float], tenure_months: int) -> float:
    """Future module: Dynamic risk-based interest rate personalization.

    Will combine base rate + risk-band premium + tenure adjustment based on `risk_score`
    and `tenure_months`. Base build returns `settings.default_annual_rate`.
    """
    _ = (risk_score, tenure_months)
    return settings.default_annual_rate


def compute_priority(application: Application) -> Optional[float]:
    """Future module: SLA-based priority queue scorer.

    Will combine remaining SLA time, risk level, and loan amount into a priority score
    used to rank pending applications on the officer queue.
    """
    _ = application
    return None
