"""REST JSON endpoints for Feature 2: risk assessment, rate breakdown, and What-If EMI simulation."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database import get_db
from app.models import Application, User
from app.security import get_current_user_optional
from app.services.risk_engine.emi_calculator import generate_amortization_schedule
from app.services.risk_engine.pricing_engine import compute_rate_breakdown
from app.services.risk_engine.service import (
    assess_and_persist_application,
    parse_application_risk_context,
)

router = APIRouter(prefix="/api", tags=["risk-and-pricing"])


class EMISimulateRequest(BaseModel):
    """Payload for the non-mutating What-If EMI & Prepayment Simulator."""

    application_id: Optional[int] = Field(default=None, ge=1)
    amount: float = Field(..., gt=0, le=100_000_000)
    tenure_months: int = Field(..., gt=0, le=360)
    annual_rate: Optional[float] = Field(default=None, ge=0, le=100)
    monthly_prepayment: float = Field(default=0.0, ge=0, le=100_000_000)
    lump_sum_prepayment: float = Field(default=0.0, ge=0, le=100_000_000)
    lump_sum_month: int = Field(default=1, ge=1, le=360)


def _require_api_user(
    user: Optional[User] = Depends(get_current_user_optional),
) -> User:
    """Require an authenticated session for JSON API endpoints (returns 401 instead of HTML redirect)."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return user


def _load_authorized_application(
    db: Session,
    application_id: int,
    current_user: User,
    *,
    officer_only: bool = False,
) -> Application:
    """Load an application and enforce officer or owning-customer access control."""
    if officer_only and current_user.role != "officer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Officer access required to trigger risk assessment.",
        )

    application = db.scalar(
        select(Application)
        .options(selectinload(Application.emi_schedule))
        .where(Application.id == application_id)
    )
    if application is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Application not found.",
        )

    is_owner = current_user.role == "customer" and application.customer_id == current_user.id
    is_officer = current_user.role == "officer"
    if not (is_owner or is_officer):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this application.",
        )
    return application


@router.post("/risk/assess/{application_id}")
def assess_application_endpoint(
    application_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(_require_api_user),
):
    """Run the ML credit-risk model, anomaly detector, and dynamic pricing engine on an application."""
    application = _load_authorized_application(
        db, application_id, current_user, officer_only=True
    )
    result = assess_and_persist_application(
        db, application, actor_user_id=current_user.id, commit=True
    )
    pred = result["prediction"]
    breakdown = result["rate_breakdown"]
    emi_summary = result["emi_summary"]

    return {
        "application_id": application.id,
        "status": application.status,
        "probability_of_default": pred["probability_of_default"],
        "risk_score_100": pred["risk_score_100"],
        "credit_health_100": pred["credit_health_100"],
        "risk_band": breakdown["risk_band"],
        "risk_band_label": breakdown["risk_band_label"],
        "rate_breakdown": breakdown,
        "monthly_emi": emi_summary.emi,
        "total_interest": emi_summary.total_interest,
        "total_payment": emi_summary.total_payment,
        "shap_drivers": pred["shap_drivers"],
        "anomalies": pred["anomalies"],
        "advisory": pred["advisory"],
        "model_version": pred["model_version"],
        "assessed_at": (
            application.risk_assessed_at.isoformat() if application.risk_assessed_at else None
        ),
    }


@router.get("/applications/{application_id}/rate-breakdown")
def get_application_rate_breakdown(
    application_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(_require_api_user),
):
    """Return personalized rate breakdown, EMI summary, amortization schedule, SHAP drivers & anomalies."""
    application = _load_authorized_application(db, application_id, current_user)
    ctx = parse_application_risk_context(application)

    effective_rate = float(
        application.final_interest_rate
        or application.interest_rate
        or settings.default_annual_rate
    )
    sim = generate_amortization_schedule(
        application.amount_requested,
        effective_rate,
        application.tenure_months,
    )

    pd_val = (
        application.probability_of_default
        if application.probability_of_default is not None
        else application.risk_score
    )
    rate_bd = ctx["rate_breakdown"]
    if rate_bd is None:
        if pd_val is not None:
            rate_bd = compute_rate_breakdown(pd_val, application.tenure_months)
        else:
            rate_bd = {
                "base_rate": effective_rate,
                "risk_band": application.risk_band or "pending_ml",
                "risk_band_label": "Standard Base Rate",
                "risk_premium": 0.0,
                "tenure_adjustment": 0.0,
                "final_annual_rate": effective_rate,
                "final_rate": effective_rate,
                "requires_scrutiny": False,
                "is_dynamic": False,
            }

    return {
        "application_id": application.id,
        "status": application.status,
        "decision_reason": application.decision_reason,
        "amount_requested": application.amount_requested,
        "tenure_months": application.tenure_months,
        "probability_of_default": pd_val,
        "risk_score_100": round(pd_val * 100.0, 1) if pd_val is not None else None,
        "credit_health_100": round((1.0 - pd_val) * 100.0, 1) if pd_val is not None else None,
        "model_version": application.model_version,
        "rate_breakdown": rate_bd,
        "emi_summary": {
            "principal": sim["principal"],
            "annual_rate": sim["annual_rate"],
            "tenure_months": sim["tenure_months"],
            "monthly_emi": sim["monthly_emi"],
            "total_interest": sim["total_interest"],
            "total_payment": sim["total_payment"],
        },
        "amortization_schedule": sim["schedule"],
        "shap_drivers": ctx["shap_drivers"],
        "anomalies": ctx["anomalies"],
        "advisory": ctx["advisory"],
    }


@router.post("/emi/simulate")
def simulate_what_if_emi(
    payload: EMISimulateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(_require_api_user),
):
    """Non-mutating What-If EMI simulator using an application's personalized risk tier or custom rate."""
    rate_bd = None
    if payload.application_id is not None:
        application = _load_authorized_application(db, payload.application_id, current_user)
        pd_val = (
            application.probability_of_default
            if application.probability_of_default is not None
            else application.risk_score
        )
        if pd_val is not None:
            rate_bd = compute_rate_breakdown(pd_val, payload.tenure_months)
            annual_rate = float(rate_bd["final_annual_rate"])
        else:
            annual_rate = float(
                payload.annual_rate
                if payload.annual_rate is not None
                else (application.interest_rate or settings.default_annual_rate)
            )
    else:
        annual_rate = float(
            payload.annual_rate
            if payload.annual_rate is not None
            else settings.default_annual_rate
        )

    sim = generate_amortization_schedule(
        payload.amount,
        annual_rate,
        payload.tenure_months,
        monthly_prepayment=payload.monthly_prepayment,
        lump_sum_prepayment=payload.lump_sum_prepayment,
        lump_sum_month=payload.lump_sum_month,
    )
    return {
        "application_id": payload.application_id,
        "rate_breakdown": rate_bd,
        "principal": sim["principal"],
        "annual_rate": sim["annual_rate"],
        "tenure_months": sim["tenure_months"],
        "effective_tenure_months": sim["effective_tenure_months"],
        "monthly_emi": sim["monthly_emi"],
        "total_interest": sim["total_interest"],
        "total_payment": sim["total_payment"],
        "interest_saved": sim["interest_saved"],
        "months_saved": sim["months_saved"],
        "schedule": sim["schedule"],
    }
