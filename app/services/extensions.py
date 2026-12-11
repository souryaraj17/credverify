"""Extension hooks for AI-ML, document forensics, dynamic pricing, and SLA priority queue.

Integration pipeline in `POST /apply` (`app/routers/customer.py`):
    check_documents -> score_risk -> get_interest_rate -> build_emi_schedule -> compute_priority

Feature 3 (SLA Priority Queue) is active via `compute_priority` and `app/services/sla_queue.py`.
Feature 1 (Document Tampering) and Feature 2 (Dynamic Interest Rate) remain cleanly stubbed
with documented return contracts so they plug in without changing callers or DB schemas.
"""

from datetime import datetime
from typing import Any, Optional

from app.config import settings
from app.models import Application
from app.services.sla_queue import (
    compute_priority_breakdown,
    ensure_application_sla_fields,
)


def check_documents(application_id: int) -> dict[str, Any]:
    """Future module (Feature 1): Document tampering detection (metadata, ELA, PDF font & OCR checks).

    Will inspect all files saved for `application_id`, compute a composite tamper score
    in [0.0, 1.0], and return verification alerts/reasons for officer review.
    """
    _ = application_id
    return {"tamper_score": None}


def score_risk(application_data: dict[str, Any]) -> dict[str, Any]:
    """Future module (Feature 2): Explainable ML credit-risk model (XGBoost/Random Forest + SHAP).

    Will predict probability of default (`risk_score` in [0.0, 1.0]) from verified
    applicant financials and return top SHAP feature attributions in `reasons`.
    When populated, both `get_interest_rate` and Feature 3's `compute_priority`
    consume `risk_score` automatically.
    """
    _ = application_data
    return {"risk_score": None, "risk_band": None, "reasons": []}


def get_interest_rate_breakdown(
    risk_score: Optional[float],
    tenure_months: int,
) -> dict[str, Any]:
    """Future module hook (Feature 2): Dynamic risk-based interest rate breakdown.

    Contract for Feature 2 implementation:
    - `base_rate`: starting annual rate (e.g., `settings.default_annual_rate`)
    - `risk_band`: `"low" | "medium" | "high" | "very_high"` (or `"pending_ml"` when `risk_score is None`)
    - `risk_premium`: annual % adjustment derived from `risk_band`
    - `tenure_adjustment`: annual % adjustment derived from `tenure_months`
    - `final_rate`: `round(base_rate + risk_premium + tenure_adjustment, 2)`
    - `is_dynamic`: `True` once Feature 2 ML risk scoring is active

    Base behavior when `risk_score is None` keeps `final_rate = settings.default_annual_rate`.
    """
    _ = tenure_months
    base_rate = float(settings.default_annual_rate)
    if risk_score is None:
        return {
            "base_rate": base_rate,
            "risk_band": "pending_ml",
            "risk_premium": 0.0,
            "tenure_adjustment": 0.0,
            "final_rate": base_rate,
            "is_dynamic": False,
        }

    # Future Feature 2 integration point: replace or calibrate band/tenure table below
    # once the trained ML risk model supplies calibrated probabilities of default.
    return {
        "base_rate": base_rate,
        "risk_band": "pending_pricing_model",
        "risk_premium": 0.0,
        "tenure_adjustment": 0.0,
        "final_rate": base_rate,
        "is_dynamic": False,
    }


def get_interest_rate(risk_score: Optional[float], tenure_months: int) -> float:
    """Return the applicable annual interest rate for an application.

    Delegates to `get_interest_rate_breakdown` so Feature 2 can plug in
    `base_rate + risk_premium + tenure_adjustment` in one place while preserving
    the scalar `float` return signature expected by `POST /apply` and `seed.py`.
    """
    breakdown = get_interest_rate_breakdown(risk_score, tenure_months)
    return float(breakdown["final_rate"])


def compute_priority(
    application: Application,
    now: Optional[datetime] = None,
) -> float:
    """Feature 3 (SLA Priority Queue): Compute priority score combining time left, risk, and amount.

    Ensures `sla_hours`, `sla_deadline`, and `sla_status` are initialized on `application`
    and returns the weighted priority score (time remaining weighted most heavily).
    """
    ensure_application_sla_fields(application, now=now)
    breakdown = compute_priority_breakdown(application, now=now)
    application.sla_status = breakdown.sla_status
    application.last_ranked_at = now or application.last_ranked_at
    return breakdown.priority_score
