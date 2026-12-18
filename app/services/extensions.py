"""Extension hooks for AI-ML, document forensics, dynamic pricing, and SLA priority queue.

Integration pipeline in `POST /apply` (`app/routers/customer.py`):
    check_documents -> score_risk -> get_interest_rate -> build_emi_schedule -> compute_priority

Feature 2 (ML Credit Risk, SHAP Explainability, Anomaly Detection & Dynamic Interest Rate)
and Feature 3 (SLA Priority Queue) are active. Feature 1 (Document Tampering) remains
cleanly stubbed until forensics checks are plugged in.
"""

from datetime import datetime
from typing import Any, Optional

from app.config import settings
from app.models import Application
from app.services.risk_engine.predictor import get_risk_predictor
from app.services.risk_engine.pricing_engine import compute_rate_breakdown
from app.services.sla_queue import (
    compute_priority_breakdown,
    ensure_application_sla_fields,
)

# Applications with tamper_score below this threshold (or None when Feature 1 is not active)
# are treated as CLEAN and automatically routed through Feature 2 risk scoring.
TAMPER_CLEAN_THRESHOLD = 0.50


def check_documents(application_id: int) -> dict[str, Any]:
    """Future module (Feature 1): Document tampering detection (metadata, ELA, PDF font & OCR checks)."""
    _ = application_id
    return {"tamper_score": None, "verdict": "CLEAN"}


def is_document_check_clean(tamper_result: Optional[dict[str, Any]]) -> bool:
    """Return True when Feature 1 marks documents CLEAN or has not flagged tampering."""
    if not tamper_result:
        return True
    verdict = str(tamper_result.get("verdict") or "CLEAN").upper()
    if verdict not in ("CLEAN", "PENDING", "NOT_CHECKED"):
        return False
    score = tamper_result.get("tamper_score")
    if score is not None and float(score) >= TAMPER_CLEAN_THRESHOLD:
        return False
    return True


def score_risk(application_data: dict[str, Any]) -> dict[str, Any]:
    """Feature 2: Explainable ML credit-risk model + SHAP drivers + anomaly analysis."""
    payload = dict(application_data)
    payload.setdefault("loan_purpose", "Personal")
    pred = get_risk_predictor().predict(payload)
    return {
        "risk_score": pred["probability_of_default"],
        "probability_of_default": pred["probability_of_default"],
        "risk_score_100": pred["risk_score_100"],
        "credit_health_100": pred["credit_health_100"],
        "risk_band": pred["risk_band"],
        "risk_band_label": pred["risk_band_label"],
        "shap_drivers": pred["shap_drivers"],
        "reasons": pred["reasons"],
        "anomalies": pred["anomalies"],
        "advisory": pred["advisory"],
        "model_version": pred["model_version"],
    }


def get_interest_rate_breakdown(
    risk_score: Optional[float],
    tenure_months: int,
) -> dict[str, Any]:
    """Feature 2: Dynamic risk-based interest rate breakdown.

    Preserves fallback `settings.default_annual_rate` when `risk_score is None`
    (e.g., if an application is held before ML scoring) and delegates to the
    pricing engine whenever a calibrated `risk_score` (PD) is present.
    """
    if risk_score is None:
        base_rate = float(settings.default_annual_rate)
        return {
            "base_rate": base_rate,
            "risk_band": "pending_ml",
            "risk_band_label": "Pending Assessment",
            "risk_premium": 0.0,
            "tenure_adjustment": 0.0,
            "final_annual_rate": base_rate,
            "final_rate": base_rate,
            "requires_scrutiny": False,
            "is_dynamic": False,
        }

    return compute_rate_breakdown(float(risk_score), int(tenure_months))


def get_interest_rate(risk_score: Optional[float], tenure_months: int) -> float:
    """Return the applicable annual interest rate for an application."""
    breakdown = get_interest_rate_breakdown(risk_score, tenure_months)
    return float(breakdown["final_rate"])


def compute_priority(
    application: Application,
    now: Optional[datetime] = None,
) -> float:
    """Feature 3 (SLA Priority Queue): Compute priority score combining time left, risk, and amount."""
    ensure_application_sla_fields(application, now=now)
    breakdown = compute_priority_breakdown(application, now=now)
    application.sla_status = breakdown.sla_status
    application.last_ranked_at = now or application.last_ranked_at
    return breakdown.priority_score
