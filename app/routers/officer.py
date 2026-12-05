"""Officer queue, application review, approve/reject decision, and audit log routes."""

from typing import Optional
from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.models import (
    APPLICATION_STATUSES,
    Application,
    AuditLog,
    InvalidStatusTransitionError,
    User,
    validate_status_transition,
)
from app.schemas import DecisionSchema, format_validation_errors
from app.security import require_csrf, require_officer
from app.services.audit import write_audit
from app.services.extensions import compute_priority
from app.templating import flash, render_template

router = APIRouter(prefix="/officer", tags=["officer"])


def _load_application_for_officer(db: Session, application_id: int) -> Application:
    """Load application with customer, documents, and EMI schedule or raise 404."""
    application = db.scalar(
        select(Application)
        .options(
            selectinload(Application.customer),
            selectinload(Application.officer),
            selectinload(Application.documents),
            selectinload(Application.emi_schedule),
        )
        .where(Application.id == application_id)
    )
    if application is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Application not found.")
    return application


@router.get("/applications")
def officer_queue(
    request: Request,
    status_filter: Optional[str] = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Display all loan applications ordered FIFO (with SLA priority extension hook)."""
    stmt = (
        select(Application)
        .options(selectinload(Application.customer))
        .order_by(Application.created_at.asc(), Application.id.asc())
    )
    active_status = status_filter if status_filter in APPLICATION_STATUSES else ""
    if active_status:
        stmt = stmt.where(Application.status == active_status)

    applications = list(db.scalars(stmt).all())

    # EXTENSION POINT: SLA-based priority queue ordering will plug in here later.
    # Example future upgrade:
    # applications.sort(key=lambda a: (compute_priority(a) or 0.0), reverse=True)
    _ = compute_priority

    return render_template(
        request,
        "officer_queue.html",
        context={
            "applications": applications,
            "active_status": active_status,
            "statuses": APPLICATION_STATUSES,
        },
        current_user=current_user,
    )


@router.get("/applications/{application_id}")
def officer_application_detail(
    application_id: int,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Display full application review page with documents, EMI schedule, and decision form."""
    application = _load_application_for_officer(db, application_id)
    return render_template(
        request,
        "officer_detail.html",
        context={"application": application, "form_data": {}, "errors": {}},
        current_user=current_user,
    )


@router.post("/applications/{application_id}/review")
def officer_start_review(
    application_id: int,
    request: Request,
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Move a submitted application into 'under_review'."""
    require_csrf(request, csrf_token)
    application = _load_application_for_officer(db, application_id)
    old_status = application.status

    try:
        validate_status_transition(old_status, "under_review")
    except InvalidStatusTransitionError as exc:
        return render_template(
            request,
            "officer_detail.html",
            context={
                "application": application,
                "form_data": {},
                "errors": {"__all__": str(exc)},
            },
            current_user=current_user,
            status_code=400,
        )

    application.status = "under_review"
    application.officer_id = current_user.id
    write_audit(
        db,
        action="status_changed",
        user_id=current_user.id,
        application_id=application.id,
        old_value=old_status,
        new_value="under_review",
    )
    db.commit()

    flash(request, f"Application #{application.id} moved to Under Review.", "info")
    return RedirectResponse(url=f"/officer/applications/{application.id}", status_code=303)


@router.post("/applications/{application_id}/decision")
def officer_decision(
    application_id: int,
    request: Request,
    decision: str = Form(""),
    reason: str = Form(""),
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Approve or reject an application under review with a mandatory reason."""
    require_csrf(request, csrf_token)
    application = _load_application_for_officer(db, application_id)
    form_data = {"decision": decision, "reason": reason}

    try:
        validated = DecisionSchema(decision=decision, reason=reason)
    except ValidationError as exc:
        return render_template(
            request,
            "officer_detail.html",
            context={
                "application": application,
                "form_data": form_data,
                "errors": format_validation_errors(exc),
            },
            current_user=current_user,
            status_code=400,
        )

    old_status = application.status
    try:
        validate_status_transition(old_status, validated.decision)
    except InvalidStatusTransitionError as exc:
        return render_template(
            request,
            "officer_detail.html",
            context={
                "application": application,
                "form_data": form_data,
                "errors": {"__all__": str(exc)},
            },
            current_user=current_user,
            status_code=400,
        )

    application.status = validated.decision
    application.officer_id = current_user.id
    application.decision_reason = validated.reason

    write_audit(
        db,
        action="status_changed",
        user_id=current_user.id,
        application_id=application.id,
        old_value=old_status,
        new_value=validated.decision,
    )
    write_audit(
        db,
        action="decision_made",
        user_id=current_user.id,
        application_id=application.id,
        old_value=old_status,
        new_value=f"{validated.decision}: {validated.reason}",
    )
    db.commit()

    flash(
        request,
        f"Application #{application.id} has been {validated.decision}.",
        "success" if validated.decision == "approved" else "warning",
    )
    return RedirectResponse(url=f"/officer/applications/{application.id}", status_code=303)


@router.get("/audit")
def officer_audit_log(
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Read-only officer view showing the latest 100 audit log entries."""
    entries = db.scalars(
        select(AuditLog)
        .options(selectinload(AuditLog.user))
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .limit(100)
    ).all()
    return render_template(
        request,
        "officer_audit.html",
        context={"entries": entries},
        current_user=current_user,
    )
