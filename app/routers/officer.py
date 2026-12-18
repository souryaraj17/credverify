"""Officer queue, SLA priority ranking, application review, decision, and audit log routes."""

from datetime import datetime
import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.models import (
    APPLICATION_STATUSES,
    SLA_STATUSES,
    Application,
    AuditLog,
    InvalidStatusTransitionError,
    User,
    utc_now,
    validate_status_transition,
)
from app.schemas import DecisionSchema, format_validation_errors
from app.security import require_csrf, require_officer
from app.services.audit import write_audit
from app.services.extensions import (
    check_documents,
    compute_priority,
    get_interest_rate_breakdown,
    parse_application_tamper_context,
    persist_tamper_result,
)
from app.services.risk_engine.service import (
    assess_and_persist_application,
    parse_application_risk_context,
)
from app.services.scheduler import get_scheduler_status
from app.services.sla_queue import (
    ACTIVE_QUEUE_STATUSES,
    PriorityBreakdown,
    SLAPriorityQueue,
    compute_priority_breakdown,
    ensure_application_sla_fields,
    format_time_remaining,
    rerank_pending_applications,
)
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


def _build_queue_view(
    db: Session,
    *,
    active_status: str = "",
    active_sla: str = "",
    sort_mode: str = "priority",
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Assemble ranked queue rows and live SLA health metrics for the officer dashboard."""
    current = now or utc_now()
    all_apps = list(
        db.scalars(
            select(Application)
            .options(selectinload(Application.customer))
            .order_by(Application.created_at.asc(), Application.id.asc())
        ).all()
    )

    summary_counts = {
        "total_pending": 0,
        "breached": 0,
        "escalated": 0,
        "at_risk": 0,
        "on_track": 0,
        "completed": 0,
    }
    breakdowns_by_id: dict[int, PriorityBreakdown] = {}
    for app in all_apps:
        ensure_application_sla_fields(app, now=current)
        bd = compute_priority_breakdown(app, now=current)
        breakdowns_by_id[app.id] = bd
        if app.status in ACTIVE_QUEUE_STATUSES:
            summary_counts["total_pending"] += 1
        summary_counts[bd.sla_status] = summary_counts.get(bd.sla_status, 0) + 1

    filtered = [
        app
        for app in all_apps
        if (not active_status or app.status == active_status)
        and (not active_sla or breakdowns_by_id[app.id].sla_status == active_sla)
    ]

    rows: list[dict[str, Any]] = []
    if sort_mode == "fifo":
        for idx, app in enumerate(filtered, start=1):
            bd = breakdowns_by_id[app.id]
            rows.append(
                {
                    "rank": idx,
                    "application": app,
                    "breakdown": bd,
                    "time_remaining": format_time_remaining(
                        app.sla_deadline,
                        app.status,
                        now=current,
                        completed_at=app.updated_at,
                    ),
                    "is_active": app.status in ACTIVE_QUEUE_STATUSES,
                    "risk_ctx": parse_application_risk_context(app),
                    "tamper_ctx": parse_application_tamper_context(app),
                }
            )
    else:
        active_apps = [a for a in filtered if a.status in ACTIVE_QUEUE_STATUSES]
        terminal_apps = [a for a in filtered if a.status not in ACTIVE_QUEUE_STATUSES]
        ranked_active = SLAPriorityQueue.rank_applications(active_apps, now=current)

        for item in ranked_active:
            app = item.application
            rows.append(
                {
                    "rank": item.rank,
                    "application": app,
                    "breakdown": item.breakdown,
                    "time_remaining": format_time_remaining(
                        app.sla_deadline,
                        app.status,
                        now=current,
                    ),
                    "is_active": True,
                    "risk_ctx": parse_application_risk_context(app),
                    "tamper_ctx": parse_application_tamper_context(app),
                }
            )

        terminal_apps.sort(key=lambda a: (a.updated_at or a.created_at, a.id), reverse=True)
        for app in terminal_apps:
            bd = breakdowns_by_id[app.id]
            rows.append(
                {
                    "rank": None,
                    "application": app,
                    "breakdown": bd,
                    "time_remaining": format_time_remaining(
                        app.sla_deadline,
                        app.status,
                        now=current,
                        completed_at=app.updated_at,
                    ),
                    "is_active": False,
                    "risk_ctx": parse_application_risk_context(app),
                    "tamper_ctx": parse_application_tamper_context(app),
                }
            )

    return {
        "rows": rows,
        "summary_counts": summary_counts,
        "now": current,
    }


@router.get("/applications")
def officer_queue(
    request: Request,
    status_filter: Optional[str] = Query(default=None, alias="status"),
    sla_filter: Optional[str] = Query(default=None, alias="sla"),
    sort: str = Query(default="priority"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Display loan applications ranked by SLA priority queue (or FIFO comparison view)."""
    active_status = status_filter if status_filter in APPLICATION_STATUSES else ""
    active_sla = sla_filter if sla_filter in SLA_STATUSES else ""
    sort_mode = "fifo" if sort == "fifo" else "priority"

    queue_data = _build_queue_view(
        db,
        active_status=active_status,
        active_sla=active_sla,
        sort_mode=sort_mode,
    )

    return render_template(
        request,
        "officer_queue.html",
        context={
            "queue_rows": queue_data["rows"],
            "summary_counts": queue_data["summary_counts"],
            "active_status": active_status,
            "active_sla": active_sla,
            "sort_mode": sort_mode,
            "statuses": APPLICATION_STATUSES,
            "sla_statuses": SLA_STATUSES,
            "scheduler_status": get_scheduler_status(),
            "ranked_at": queue_data["now"],
        },
        current_user=current_user,
    )


@router.post("/applications/rerank")
def officer_rerank_queue(
    request: Request,
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Manually trigger SLA priority re-ranking and escalation flagging."""
    require_csrf(request, csrf_token)
    summary = rerank_pending_applications(db, actor_user_id=current_user.id)
    flash(
        request,
        (
            f"SLA queue re-ranked: {summary['ranked_count']} pending application(s) scored "
            f"({summary['escalated_count']} escalated, {summary['breached_count']} breached)."
        ),
        "info",
    )
    return RedirectResponse(url="/officer/applications", status_code=303)


@router.get("/applications/queue-data")
def officer_queue_data(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    sla_filter: Optional[str] = Query(default=None, alias="sla"),
    sort: str = Query(default="priority"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Return live JSON snapshot of the ranked SLA priority queue for live-refresh UI."""
    _ = current_user
    active_status = status_filter if status_filter in APPLICATION_STATUSES else ""
    active_sla = sla_filter if sla_filter in SLA_STATUSES else ""
    sort_mode = "fifo" if sort == "fifo" else "priority"
    queue_data = _build_queue_view(
        db,
        active_status=active_status,
        active_sla=active_sla,
        sort_mode=sort_mode,
    )
    scheduler = get_scheduler_status()
    return JSONResponse(
        {
            "generated_at": queue_data["now"].isoformat(),
            "sort_mode": sort_mode,
            "summary_counts": queue_data["summary_counts"],
            "scheduler": {
                "enabled": scheduler["enabled"],
                "running": scheduler["running"],
                "interval_seconds": scheduler["interval_seconds"],
                "last_run_at": (
                    scheduler["last_run_at"].isoformat() if scheduler["last_run_at"] else None
                ),
            },
            "applications": [
                {
                    "id": row["application"].id,
                    "rank": row["rank"],
                    "customer_name": row["application"].customer.full_name,
                    "status": row["application"].status,
                    "amount_requested": row["application"].amount_requested,
                    "probability_of_default": (
                        row["application"].probability_of_default
                        if row["application"].probability_of_default is not None
                        else row["application"].risk_score
                    ),
                    "risk_band": row["application"].risk_band,
                    "final_interest_rate": (
                        row["application"].final_interest_rate or row["application"].interest_rate
                    ),
                    "priority_score": row["breakdown"].priority_score,
                    "tamper_score": row["application"].tamper_score,
                    "tamper_status": row["tamper_ctx"]["tamper_status"],
                    "duplicate_count": len(row["tamper_ctx"]["duplicate_matches"]),
                    "sla_status": row["breakdown"].sla_status,
                    "hours_remaining": row["breakdown"].hours_remaining,
                    "time_remaining": row["time_remaining"],
                    "sla_deadline": (
                        row["application"].sla_deadline.isoformat()
                        if row["application"].sla_deadline
                        else None
                    ),
                }
                for row in queue_data["rows"]
            ],
        }
    )


def _officer_detail_context(
    application: Application,
    *,
    now: Optional[datetime] = None,
    form_data: Optional[dict[str, Any]] = None,
    errors: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Assemble template context for the officer application review page."""
    current = now or utc_now()
    ensure_application_sla_fields(application, now=current)
    sla_breakdown = compute_priority_breakdown(application, now=current)
    sla_time_remaining = format_time_remaining(
        application.sla_deadline,
        application.status,
        now=current,
        completed_at=application.updated_at,
    )
    risk_ctx = parse_application_risk_context(application)
    rate_breakdown = risk_ctx["rate_breakdown"]
    if rate_breakdown is None:
        rate_breakdown = get_interest_rate_breakdown(
            application.risk_score, application.tenure_months
        )

    total_interest = round(sum(r.interest_part for r in application.emi_schedule), 2)
    total_payment = round(sum(r.emi for r in application.emi_schedule), 2)

    return {
        "application": application,
        "sla_breakdown": sla_breakdown,
        "sla_time_remaining": sla_time_remaining,
        "rate_breakdown": rate_breakdown,
        "shap_drivers": risk_ctx["shap_drivers"],
        "anomalies": risk_ctx["anomalies"],
        "advisory": risk_ctx["advisory"],
        "tamper_context": parse_application_tamper_context(application),
        "total_interest": total_interest,
        "total_payment": total_payment,
        "form_data": form_data or {},
        "errors": errors or {},
    }


@router.get("/applications/{application_id}")
def officer_application_detail(
    application_id: int,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Display full application review page with SLA priority, AI risk/anomalies, and decision form."""
    application = _load_application_for_officer(db, application_id)
    return render_template(
        request,
        "officer_detail.html",
        context=_officer_detail_context(application),
        current_user=current_user,
    )


@router.post("/applications/{application_id}/reassess")
def officer_reassess_risk(
    application_id: int,
    request: Request,
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Officer action to re-run the AI risk model, anomaly detector, and dynamic pricing engine."""
    require_csrf(request, csrf_token)
    application = _load_application_for_officer(db, application_id)
    result = assess_and_persist_application(
        db, application, actor_user_id=current_user.id, commit=True
    )
    pred = result["prediction"]
    flash(
        request,
        (
            f"AI risk assessment updated for Application #{application.id}: "
            f"Score {pred['risk_score_100']:.1f}/100 ({pred['risk_band_label']}), "
            f"Rate {application.final_interest_rate:.2f}% p.a., "
            f"{len(pred['anomalies'])} anomaly flag(s)."
        ),
        "info",
    )
    return RedirectResponse(url=f"/officer/applications/{application.id}", status_code=303)


@router.post("/applications/{application_id}/verify-documents")
def officer_verify_documents(
    application_id: int,
    request: Request,
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Re-run Feature 1 document tampering and duplicate verification for an application."""
    require_csrf(request, csrf_token)
    application = _load_application_for_officer(db, application_id)
    tamper_result = check_documents(application.id, db=db)
    persist_tamper_result(db, application, tamper_result, actor_id=current_user.id)
    application.priority_score = compute_priority(application)
    db.commit()

    flash(
        request,
        (
            f"Document forensics re-run for Application #{application.id}: "
            f"Tamper Score {application.tamper_score:.1f}/100 ({tamper_result['routing_decision']})."
        ),
        "warning" if tamper_result["is_suspicious"] else "success",
    )
    return RedirectResponse(url=f"/officer/applications/{application.id}", status_code=303)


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
            context=_officer_detail_context(application, errors={"__all__": str(exc)}),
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
    now = utc_now()
    ensure_application_sla_fields(application, now=now)

    def _error_response(errors: dict[str, str]):
        return render_template(
            request,
            "officer_detail.html",
            context=_officer_detail_context(
                application, now=now, form_data=form_data, errors=errors
            ),
            current_user=current_user,
            status_code=400,
        )

    try:
        validated = DecisionSchema(decision=decision, reason=reason)
    except ValidationError as exc:
        return _error_response(format_validation_errors(exc))

    old_status = application.status
    try:
        validate_status_transition(old_status, validated.decision)
    except InvalidStatusTransitionError as exc:
        return _error_response({"__all__": str(exc)})

    application.status = validated.decision
    application.officer_id = current_user.id
    application.decision_reason = validated.reason
    application.sla_status = "completed"
    application.last_ranked_at = now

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
