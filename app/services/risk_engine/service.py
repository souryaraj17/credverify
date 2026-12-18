"""High-level orchestration for assessing an Application ORM record and persisting results."""

from __future__ import annotations

import json
from typing import Any, Optional

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.models import Application, EMISchedule, utc_now
from app.services.audit import write_audit
from app.services.emi import build_emi_schedule
from app.services.risk_engine.predictor import get_risk_predictor
from app.services.risk_engine.pricing_engine import compute_rate_breakdown
from app.services.sla_queue import compute_priority_breakdown, ensure_application_sla_fields


def extract_applicant_payload(application: Application) -> dict[str, Any]:
    """Extract the 7 raw applicant fields from an Application ORM instance."""
    return {
        "loan_purpose": application.loan_purpose,
        "amount_requested": application.amount_requested,
        "tenure_months": application.tenure_months,
        "monthly_income": application.monthly_income,
        "employment_type": application.employment_type,
        "years_employed": application.years_employed,
        "age": application.age,
    }


def parse_application_risk_context(application: Application) -> dict[str, Any]:
    """Deserialize persisted JSON fields (`rate_breakdown`, `shap_drivers`, `anomalies`, `advisory`)."""
    rate_breakdown = None
    if application.rate_breakdown_json:
        try:
            rate_breakdown = json.loads(application.rate_breakdown_json)
        except ValueError:
            rate_breakdown = None

    shap_drivers: list[dict[str, Any]] = []
    if getattr(application, "shap_drivers_json", None):
        try:
            loaded = json.loads(application.shap_drivers_json)
            if isinstance(loaded, list):
                shap_drivers = loaded
        except ValueError:
            shap_drivers = []

    anomalies: list[dict[str, Any]] = []
    advisory: Optional[dict[str, Any]] = None
    if getattr(application, "anomalies_json", None):
        try:
            payload = json.loads(application.anomalies_json)
            if isinstance(payload, dict):
                anomalies = list(payload.get("anomalies", []))
                advisory = payload.get("advisory")
            elif isinstance(payload, list):
                anomalies = payload
        except ValueError:
            pass

    if rate_breakdown is None and application.probability_of_default is not None:
        rate_breakdown = compute_rate_breakdown(
            application.probability_of_default, application.tenure_months
        )

    return {
        "rate_breakdown": rate_breakdown,
        "shap_drivers": shap_drivers,
        "anomalies": anomalies,
        "advisory": advisory,
    }


def apply_risk_and_pricing_to_application(
    application: Application,
    *,
    now=None,
) -> dict[str, Any]:
    """Run ML risk prediction, anomaly checks, dynamic pricing, and EMI calculation on `application`.

    Mutates fields on `application` in-memory and returns the full assessment dictionary
    plus the newly computed `EMISummary` so callers can persist `EMISchedule` rows.
    """
    current = now or utc_now()
    predictor = get_risk_predictor()
    prediction = predictor.predict(extract_applicant_payload(application))

    pd_val = float(prediction["probability_of_default"])
    breakdown = compute_rate_breakdown(pd_val, application.tenure_months)
    final_rate = float(breakdown["final_annual_rate"])

    emi_summary = build_emi_schedule(
        application.amount_requested, final_rate, application.tenure_months
    )

    # Persist all Feature 2 fields + keep legacy `risk_score` / `interest_rate` / `emi` synced
    application.probability_of_default = pd_val
    application.risk_score = pd_val
    application.risk_band = breakdown["risk_band"]
    application.base_rate = breakdown["base_rate"]
    application.risk_premium = breakdown["risk_premium"]
    application.tenure_adjustment = breakdown["tenure_adjustment"]
    application.final_interest_rate = final_rate
    application.interest_rate = final_rate
    application.monthly_emi = emi_summary.emi
    application.emi = emi_summary.emi
    application.shap_drivers_json = json.dumps(prediction["shap_drivers"])
    application.anomalies_json = json.dumps(
        {
            "anomalies": prediction["anomalies"],
            "advisory": prediction["advisory"],
        }
    )
    application.rate_breakdown_json = json.dumps(breakdown)
    application.model_version = prediction["model_version"]
    application.risk_assessed_at = current

    # Refresh SLA priority so Feature 3 immediately incorporates the calibrated ML risk score
    ensure_application_sla_fields(application, now=current)
    sla_bd = compute_priority_breakdown(application, now=current)
    application.priority_score = sla_bd.priority_score
    application.sla_status = sla_bd.sla_status
    application.last_ranked_at = current

    return {
        "prediction": prediction,
        "rate_breakdown": breakdown,
        "emi_summary": emi_summary,
    }


def assess_and_persist_application(
    db: Session,
    application: Application,
    *,
    actor_user_id: Optional[int] = None,
    commit: bool = True,
) -> dict[str, Any]:
    """Re-score an existing persisted application, replace its EMI schedule, and write an audit log."""
    old_rate = application.interest_rate
    old_pd = application.probability_of_default
    now = utc_now()

    result = apply_risk_and_pricing_to_application(application, now=now)
    emi_summary = result["emi_summary"]

    db.execute(delete(EMISchedule).where(EMISchedule.application_id == application.id))
    db.flush()
    for row in emi_summary.schedule:
        db.add(
            EMISchedule(
                application_id=application.id,
                month_no=row.month_no,
                opening_balance=row.opening_balance,
                emi=row.emi,
                interest_part=row.interest_part,
                principal_part=row.principal_part,
                closing_balance=row.closing_balance,
            )
        )

    old_desc = (
        f"pd={old_pd:.4f};rate={old_rate}"
        if old_pd is not None
        else f"pd=None;rate={old_rate}"
    )
    new_desc = (
        f"pd={application.probability_of_default:.4f};"
        f"score_100={result['prediction']['risk_score_100']:.1f};"
        f"band={application.risk_band};"
        f"rate={application.final_interest_rate:.2f}%;"
        f"anomalies={len(result['prediction']['anomalies'])}"
    )
    write_audit(
        db,
        action="risk_assessed",
        user_id=actor_user_id,
        application_id=application.id,
        old_value=old_desc,
        new_value=new_desc,
    )

    if commit:
        db.commit()
        db.refresh(application)

    return result
