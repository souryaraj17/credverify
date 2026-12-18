"""Extension hooks for AI-ML, document forensics, dynamic pricing, and SLA priority queue.

Integration pipeline in `POST /apply` (`app/routers/customer.py`):
    check_documents -> (manual review alert if suspicious) -> score_risk -> get_interest_rate -> EMI -> compute_priority

All three core features (Feature 1 Document Tampering Detection, Feature 2 ML Risk & Dynamic
Interest Rate, and Feature 3 SLA Priority Queue) are active and interconnected.
"""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.models import Application, Document, utc_now
from app.services.audit import log_audit_event
from app.services.risk_engine.predictor import get_risk_predictor
from app.services.risk_engine.pricing_engine import compute_rate_breakdown
from app.services.sla_queue import (
    compute_priority_breakdown,
    ensure_application_sla_fields,
)
from app.services.tamper_detection.scorer import (
    DEFAULT_SUSPICIOUS_THRESHOLD,
    analyze_application_documents,
)

# Applications with tamper_score >= 50 (0-100 scale) or MANUAL_REVIEW routing are held for review
TAMPER_CLEAN_THRESHOLD = DEFAULT_SUSPICIOUS_THRESHOLD


def check_documents(
    application_id: int,
    *,
    documents: Optional[list[Document]] = None,
    applicant_data: Optional[dict[str, Any]] = None,
    db: Optional[Session] = None,
    use_ml_model: bool = True,
) -> dict[str, Any]:
    """Feature 1: Run metadata, ELA, PDF font, OCR cross-check, and duplicate detection."""
    docs = list(documents or [])
    app_data = dict(applicant_data or {})

    if db is not None and not docs:
        app_row = db.scalar(
            select(Application)
            .options(selectinload(Application.documents), selectinload(Application.customer))
            .where(Application.id == application_id)
        )
        if app_row is not None:
            docs = list(app_row.documents)
            if not app_data:
                app_data = {
                    "customer_id": app_row.customer_id,
                    "full_name": app_row.customer.full_name if app_row.customer else "",
                    "email": app_row.customer.email if app_row.customer else "",
                    "loan_purpose": app_row.loan_purpose,
                    "amount_requested": app_row.amount_requested,
                    "monthly_income": app_row.monthly_income,
                }

    if not docs and db is None:
        return {
            "application_id": application_id,
            "status": "UNTAMPERED",
            "tamper_score": 0.0,
            "is_suspicious": False,
            "routing_decision": "CLEAN",
            "verdict": "CLEAN",
            "scoring_mode": "heuristic_fallback",
            "flagged_metadata": [],
            "flagged_credentials": [],
            "sub_scores": {
                "metadata_score": 0.0,
                "ela_score": 0.0,
                "font_anomaly_score": 0.0,
                "ocr_mismatch_score": 0.0,
                "duplicate_score": 0.0,
                "documents": [],
            },
            "reasons": [],
            "warnings": [],
            "ela_image_url": None,
            "ela_image_path": None,
            "ela_paths_by_doc_id": {},
            "ocr_data": {"extracted": {}, "mismatches": [], "entered": {}},
            "duplicate_matches": [],
        }

    return analyze_application_documents(
        application_id,
        docs,
        applicant_data=app_data,
        db=db,
        use_ml_model=use_ml_model,
    )


def persist_tamper_result(
    db: Session,
    application: Application,
    tamper_result: dict[str, Any],
    *,
    actor_id: Optional[int] = None,
) -> None:
    """Persist Feature 1 verification outputs onto `Application`, `Document`s, and `AuditLog`."""
    now = utc_now()
    application.tamper_score = float(tamper_result.get("tamper_score") or 0.0)
    is_suspicious = bool(tamper_result.get("is_suspicious"))
    application.tamper_status = "manual_review" if is_suspicious else "clean"
    application.sub_scores_json = json.dumps(tamper_result.get("sub_scores") or {})
    application.tamper_reasons_json = json.dumps(
        {
            "status": tamper_result.get("status") or ("TAMPERED" if is_suspicious else "UNTAMPERED"),
            "reasons": tamper_result.get("reasons") or [],
            "warnings": tamper_result.get("warnings") or [],
            "scoring_mode": tamper_result.get("scoring_mode"),
            "routing_decision": tamper_result.get("routing_decision"),
            "flagged_metadata": tamper_result.get("flagged_metadata") or [],
            "flagged_credentials": tamper_result.get("flagged_credentials") or [],
        }
    )
    application.ela_image_path = tamper_result.get("ela_image_path")
    application.ocr_extracted_json = json.dumps(tamper_result.get("ocr_data") or {})
    application.duplicate_flags_json = json.dumps(tamper_result.get("duplicate_matches") or [])
    application.tamper_checked_at = now

    if is_suspicious or application.risk_band == "very_high":
        application.approval_tier = "manager_review"
    else:
        application.approval_tier = "standard"

    doc_map = {d.id: d for d in application.documents}
    for doc_entry in (tamper_result.get("sub_scores") or {}).get("documents", []):
        doc_id = doc_entry.get("document_id")
        doc_obj = doc_map.get(doc_id)
        if doc_obj is not None:
            doc_obj.tamper_score = float(doc_entry.get("tamper_score") or 0.0)
            doc_obj.tamper_status = (
                "manual_review"
                if doc_entry.get("routing_decision") == "MANUAL_REVIEW"
                else "clean"
            )
            doc_obj.ela_image_path = doc_entry.get("ela_image_path")
            doc_obj.verification_json = json.dumps(doc_entry)

    log_audit_event(
        db,
        action="tamper_checked",
        actor_id=actor_id,
        entity_type="application",
        entity_id=application.id,
        application_id=application.id,
        new_value=(
            f"tamper_score={application.tamper_score:.2f};"
            f"routing={tamper_result.get('routing_decision')};"
            f"mode={tamper_result.get('scoring_mode')}"
        ),
        payload={
            "tamper_score": application.tamper_score,
            "routing_decision": tamper_result.get("routing_decision"),
            "scoring_mode": tamper_result.get("scoring_mode"),
            "reasons": tamper_result.get("reasons") or [],
        },
    )

    dup_matches = tamper_result.get("duplicate_matches") or []
    if dup_matches:
        log_audit_event(
            db,
            action="duplicate_flagged",
            actor_id=actor_id,
            entity_type="application",
            entity_id=application.id,
            application_id=application.id,
            new_value=f"matches={len(dup_matches)};top_app={dup_matches[0].get('application_id')}",
            payload={"duplicate_matches": dup_matches},
        )


def is_document_check_clean(tamper_result: Optional[dict[str, Any]]) -> bool:
    """Return True when Feature 1 marks documents CLEAN or has not flagged tampering."""
    if not tamper_result:
        return True
    if tamper_result.get("is_suspicious"):
        return False
    verdict = str(
        tamper_result.get("routing_decision") or tamper_result.get("verdict") or "CLEAN"
    ).upper()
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
    """Feature 2: Dynamic risk-based interest rate breakdown."""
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


def parse_application_tamper_context(application: Application) -> dict[str, Any]:
    """Deserialize persisted Feature 1 verification JSON fields for routes and templates."""
    sub_scores: dict[str, Any] = {}
    if getattr(application, "sub_scores_json", None):
        try:
            loaded = json.loads(application.sub_scores_json)
            if isinstance(loaded, dict):
                sub_scores = loaded
        except ValueError:
            pass

    reasons_payload: dict[str, Any] = {}
    if getattr(application, "tamper_reasons_json", None):
        try:
            loaded = json.loads(application.tamper_reasons_json)
            if isinstance(loaded, dict):
                reasons_payload = loaded
        except ValueError:
            pass

    ocr_data: dict[str, Any] = {}
    if getattr(application, "ocr_extracted_json", None):
        try:
            loaded = json.loads(application.ocr_extracted_json)
            if isinstance(loaded, dict):
                ocr_data = loaded
        except ValueError:
            pass

    duplicate_matches: list[dict[str, Any]] = []
    if getattr(application, "duplicate_flags_json", None):
        try:
            loaded = json.loads(application.duplicate_flags_json)
            if isinstance(loaded, list):
                duplicate_matches = loaded
        except ValueError:
            pass

    docs_list = list(sub_scores.get("documents") or [])
    ela_url = next((d.get("ela_image_url") for d in docs_list if d.get("ela_image_url")), None)
    if ela_url is None:
        for doc in getattr(application, "documents", []) or []:
            if getattr(doc, "ela_image_path", None):
                ela_url = f"/documents/{doc.id}/ela"
                break

    is_suspicious = getattr(application, "tamper_status", None) == "manual_review"
    return {
        "status": reasons_payload.get("status") or ("TAMPERED" if is_suspicious else "UNTAMPERED"),
        "tamper_score": application.tamper_score,
        "tamper_status": getattr(application, "tamper_status", None) or "pending",
        "is_suspicious": is_suspicious,
        "sub_scores": sub_scores,
        "documents": docs_list,
        "flagged_metadata": list(reasons_payload.get("flagged_metadata") or []),
        "flagged_credentials": list(reasons_payload.get("flagged_credentials") or []),
        "reasons": list(reasons_payload.get("reasons") or []),
        "warnings": list(reasons_payload.get("warnings") or []),
        "scoring_mode": reasons_payload.get("scoring_mode") or "heuristic_fallback",
        "routing_decision": reasons_payload.get("routing_decision") or (
            "MANUAL_REVIEW" if is_suspicious else "CLEAN"
        ),
        "ela_image_url": ela_url,
        "ocr_data": ocr_data,
        "duplicate_matches": duplicate_matches,
    }
