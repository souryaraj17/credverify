"""Customer loan portal, document download, and public EMI calculator routes."""

import json
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database import get_db
from app.models import Application, Document, EMISchedule, User, utc_now
from app.schemas import (
    EMPLOYMENT_TYPES,
    LOAN_PURPOSES,
    TENURE_OPTIONS,
    EMICalculatorSchema,
    LoanApplicationSchema,
    format_validation_errors,
)
from app.security import (
    get_current_user_optional,
    require_authenticated_user,
    require_csrf,
    require_customer,
    require_officer,
)
from app.services.audit import write_audit
from app.services.emi import build_emi_schedule
from app.services.extensions import (
    check_documents,
    compute_priority,
    get_interest_rate,
    get_interest_rate_breakdown,
    is_document_check_clean,
    parse_application_tamper_context,
    persist_tamper_result,
)
from app.services.risk_engine.service import (
    apply_risk_and_pricing_to_application,
    parse_application_risk_context,
)
from app.services.sla_queue import ensure_application_sla_fields, format_time_remaining
from app.services.storage import (
    FileValidationError,
    resolve_stored_path,
    save_validated_bytes,
    validate_upload_file,
)
from app.templating import flash, render_template

router = APIRouter(tags=["customer"])


def _apply_context(
    form_data: Optional[dict] = None,
    errors: Optional[dict[str, str]] = None,
) -> dict:
    """Shared template context for the loan application form."""
    return {
        "purposes": LOAN_PURPOSES,
        "tenures": TENURE_OPTIONS,
        "employment_types": EMPLOYMENT_TYPES,
        "form_data": form_data or {},
        "errors": errors or {},
    }


@router.get("/emi-calculator")
def emi_calculator_page(
    request: Request,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Render public standalone EMI calculator with default sample inputs."""
    form_data = {
        "amount": "100000",
        "annual_rate": str(settings.default_annual_rate),
        "tenure_months": "12",
    }
    summary = build_emi_schedule(100000.0, settings.default_annual_rate, 12)
    return render_template(
        request,
        "emi_calculator.html",
        context={"form_data": form_data, "errors": {}, "summary": summary},
        current_user=current_user,
    )


@router.post("/emi-calculator")
def emi_calculator_submit(
    request: Request,
    amount: str = Form(""),
    annual_rate: str = Form(""),
    tenure_months: str = Form(""),
    csrf_token: str = Form(""),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Compute EMI and amortization schedule from standalone calculator inputs."""
    require_csrf(request, csrf_token)
    form_data = {
        "amount": amount,
        "annual_rate": annual_rate,
        "tenure_months": tenure_months,
    }

    try:
        validated = EMICalculatorSchema(
            amount=amount,
            annual_rate=annual_rate,
            tenure_months=tenure_months,
        )
    except ValidationError as exc:
        return render_template(
            request,
            "emi_calculator.html",
            context={
                "form_data": form_data,
                "errors": format_validation_errors(exc),
                "summary": None,
            },
            current_user=current_user,
            status_code=400,
        )

    summary = build_emi_schedule(
        validated.amount, validated.annual_rate, validated.tenure_months
    )
    return render_template(
        request,
        "emi_calculator.html",
        context={"form_data": form_data, "errors": {}, "summary": summary},
        current_user=current_user,
    )


@router.get("/dashboard")
def customer_dashboard(
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_customer),
):
    """List the logged-in customer's loan applications."""
    applications = db.scalars(
        select(Application)
        .where(Application.customer_id == current_user.id)
        .order_by(Application.created_at.desc(), Application.id.desc())
    ).all()
    return render_template(
        request,
        "dashboard.html",
        context={"applications": applications},
        current_user=current_user,
    )


@router.get("/apply")
def apply_page(
    request: Request,
    current_user: User = Depends(require_customer),
):
    """Render loan application submission form."""
    return render_template(
        request,
        "apply.html",
        context=_apply_context(),
        current_user=current_user,
    )


@router.post("/apply")
async def apply_submit(
    request: Request,
    loan_purpose: str = Form(""),
    amount_requested: str = Form(""),
    tenure_months: str = Form(""),
    monthly_income: str = Form(""),
    employment_type: str = Form(""),
    years_employed: str = Form(""),
    age: str = Form(""),
    salary_slip: Optional[UploadFile] = File(None),
    id_proof: Optional[UploadFile] = File(None),
    bank_statement: Optional[UploadFile] = File(None),
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_customer),
):
    """Validate and submit a loan application with documents, extension hooks, and EMI schedule."""
    require_csrf(request, csrf_token)
    form_data = {
        "loan_purpose": loan_purpose,
        "amount_requested": amount_requested,
        "tenure_months": tenure_months,
        "monthly_income": monthly_income,
        "employment_type": employment_type,
        "years_employed": years_employed,
        "age": age,
    }
    errors: dict[str, str] = {}

    validated: Optional[LoanApplicationSchema] = None
    try:
        validated = LoanApplicationSchema(
            loan_purpose=loan_purpose,
            amount_requested=amount_requested,
            tenure_months=tenure_months,
            monthly_income=monthly_income,
            employment_type=employment_type,
            years_employed=years_employed,
            age=age,
        )
    except ValidationError as exc:
        errors.update(format_validation_errors(exc))

    # Validate uploaded files before touching DB or disk
    validated_uploads: list[tuple[str, str, str, bytes]] = []
    file_slots = [
        ("salary_slip", "Salary slip", salary_slip, True),
        ("id_proof", "ID proof", id_proof, True),
        ("bank_statement", "Bank statement", bank_statement, False),
    ]
    for doc_type, label, upload, required in file_slots:
        has_file = upload is not None and bool((upload.filename or "").strip())
        if not has_file:
            if required:
                errors[doc_type] = f"{label} is required."
            continue
        try:
            orig_name, mime_type, content = await validate_upload_file(upload, label=label)
            validated_uploads.append((doc_type, orig_name, mime_type, content))
        except FileValidationError as exc:
            errors[doc_type] = str(exc)

    if errors or validated is None:
        return render_template(
            request,
            "apply.html",
            context=_apply_context(form_data=form_data, errors=errors),
            current_user=current_user,
            status_code=400,
        )

    application = Application(
        customer_id=current_user.id,
        loan_purpose=validated.loan_purpose,
        amount_requested=validated.amount_requested,
        tenure_months=validated.tenure_months,
        monthly_income=validated.monthly_income,
        employment_type=validated.employment_type,
        years_employed=validated.years_employed,
        age=validated.age,
        status="submitted",
    )
    db.add(application)
    db.flush()

    saved_docs: list[Document] = []
    for doc_type, orig_name, mime_type, content in validated_uploads:
        stored = save_validated_bytes(application.id, orig_name, mime_type, content)
        doc = Document(
            application_id=application.id,
            doc_type=doc_type,
            original_filename=stored.original_filename,
            stored_path=stored.stored_path,
            content_type=stored.content_type,
            size_bytes=stored.size_bytes,
        )
        db.add(doc)
        saved_docs.append(doc)
    db.flush()

    # Extension pipeline order: check_documents -> ML risk & anomaly check -> dynamic pricing -> EMI -> SLA priority
    now = utc_now()
    application.created_at = now

    applicant_payload = {
        "customer_id": current_user.id,
        "full_name": current_user.full_name,
        "email": current_user.email,
        "loan_purpose": application.loan_purpose,
        "amount_requested": application.amount_requested,
        "tenure_months": application.tenure_months,
        "monthly_income": application.monthly_income,
        "employment_type": application.employment_type,
        "years_employed": application.years_employed,
        "age": application.age,
    }
    tamper_result = check_documents(
        application.id,
        documents=saved_docs,
        applicant_data=applicant_payload,
        db=db,
    )
    persist_tamper_result(db, application, tamper_result, actor_id=current_user.id)

    assessed_result = None
    if is_document_check_clean(tamper_result):
        assessed_result = apply_risk_and_pricing_to_application(application, now=now)
        emi_summary = assessed_result["emi_summary"]
    else:
        rate_breakdown = get_interest_rate_breakdown(None, application.tenure_months)
        interest_rate = get_interest_rate(None, application.tenure_months)
        application.interest_rate = interest_rate
        application.final_interest_rate = interest_rate
        application.rate_breakdown_json = json.dumps(rate_breakdown)
        emi_summary = build_emi_schedule(
            application.amount_requested, interest_rate, application.tenure_months
        )
        application.emi = emi_summary.emi
        application.monthly_emi = emi_summary.emi
        ensure_application_sla_fields(application, now=now)
        application.priority_score = compute_priority(application, now=now)
        application.last_ranked_at = now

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

    write_audit(
        db,
        action="application_submitted",
        user_id=current_user.id,
        application_id=application.id,
        new_value=(
            f"status=submitted;purpose={application.loan_purpose};"
            f"amount={application.amount_requested:.2f};tenure={application.tenure_months}"
        ),
    )
    for doc in saved_docs:
        write_audit(
            db,
            action="document_uploaded",
            user_id=current_user.id,
            application_id=application.id,
            new_value=(
                f"doc_type={doc.doc_type};filename={doc.original_filename};"
                f"size_bytes={doc.size_bytes}"
            ),
        )
    if assessed_result is not None:
        pred = assessed_result["prediction"]
        write_audit(
            db,
            action="risk_assessed",
            user_id=current_user.id,
            application_id=application.id,
            new_value=(
                f"pd={application.probability_of_default:.4f};"
                f"score_100={pred['risk_score_100']:.1f};"
                f"band={application.risk_band};"
                f"rate={application.final_interest_rate:.2f}%;"
                f"anomalies={len(pred['anomalies'])}"
            ),
        )

    db.commit()
    if application.tamper_status == "manual_review":
        flash(
            request,
            (
                f"Application #{application.id} submitted and flagged for officer document review "
                f"(Tamper Score: {application.tamper_score:.1f}/100). Estimated EMI: ₹{application.emi:,.2f}/mo."
            ),
            "warning",
        )
    else:
        flash(
            request,
            f"Application #{application.id} submitted successfully! Estimated EMI: ₹{application.emi:,.2f}/mo.",
            "success",
        )
    return RedirectResponse(url=f"/applications/{application.id}", status_code=303)


@router.get("/applications/{application_id}")
def application_detail(
    application_id: int,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_customer),
):
    """Display full loan application details, timeline, documents, and EMI schedule."""
    application = db.scalar(
        select(Application)
        .options(
            selectinload(Application.documents),
            selectinload(Application.emi_schedule),
            selectinload(Application.officer),
        )
        .where(Application.id == application_id)
    )
    if application is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Application not found.")
    if application.customer_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to view this application.",
        )

    sla_time_remaining = format_time_remaining(
        application.sla_deadline,
        application.status,
        completed_at=application.updated_at,
    )
    risk_ctx = parse_application_risk_context(application)
    rate_breakdown = risk_ctx["rate_breakdown"]
    if rate_breakdown is None:
        rate_breakdown = get_interest_rate_breakdown(
            application.risk_score, application.tenure_months
        )

    if application.emi_schedule:
        total_interest = round(sum(r.interest_part for r in application.emi_schedule), 2)
        total_payment = round(sum(r.emi for r in application.emi_schedule), 2)
    else:
        fallback_sched = build_emi_schedule(
            application.amount_requested,
            application.interest_rate or settings.default_annual_rate,
            application.tenure_months,
        )
        total_interest = fallback_sched.total_interest
        total_payment = fallback_sched.total_payment

    return render_template(
        request,
        "application_detail.html",
        context={
            "application": application,
            "sla_time_remaining": sla_time_remaining,
            "rate_breakdown": rate_breakdown,
            "shap_drivers": risk_ctx["shap_drivers"],
            "anomalies": risk_ctx["anomalies"],
            "advisory": risk_ctx["advisory"],
            "tamper_context": parse_application_tamper_context(application),
            "total_interest": total_interest,
            "total_payment": total_payment,
            "tenure_options": TENURE_OPTIONS,
        },
        current_user=current_user,
    )


def _authorize_application_access(application: Application, user: User) -> None:
    """Allow access to owning customer, officer, or admin."""
    is_owner = user.role == "customer" and application.customer_id == user.id
    if not (is_owner or user.role in ("officer", "admin")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this resource.",
        )


@router.get("/applications/{application_id}/verification")
def get_application_verification(
    application_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated_user),
):
    """Return full Feature 1 tamper, ELA, OCR, and duplicate verification details as JSON."""
    application = db.scalar(
        select(Application)
        .options(selectinload(Application.documents))
        .where(Application.id == application_id)
    )
    if application is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Application not found.")
    _authorize_application_access(application, current_user)

    ctx = parse_application_tamper_context(application)
    return JSONResponse(
        {
            "application_id": application.id,
            "status": ctx["status"],
            "tamper_score": ctx["tamper_score"],
            "tamper_status": ctx["tamper_status"],
            "is_suspicious": ctx["is_suspicious"],
            "routing_decision": ctx["routing_decision"],
            "scoring_mode": ctx["scoring_mode"],
            "flagged_metadata": ctx["flagged_metadata"],
            "flagged_credentials": ctx["flagged_credentials"],
            "sub_scores": ctx["sub_scores"],
            "reasons": ctx["reasons"],
            "warnings": ctx["warnings"],
            "ela_image_url": ctx["ela_image_url"],
            "ocr_data": ctx["ocr_data"],
            "duplicate_matches": ctx["duplicate_matches"],
            "checked_at": (
                application.tamper_checked_at.isoformat()
                if application.tamper_checked_at
                else None
            ),
        }
    )


@router.get("/documents/{document_id}/download")
def download_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated_user),
):
    """Allow document download only by the owning customer or an officer."""
    document = db.scalar(
        select(Document)
        .options(selectinload(Document.application))
        .where(Document.id == document_id)
    )
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    is_owner = (
        current_user.role == "customer"
        and document.application.customer_id == current_user.id
    )
    is_officer = current_user.role == "officer"
    if not (is_owner or is_officer):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to download this document.",
        )

    try:
        file_path = resolve_stored_path(document.stored_path)
    except FileValidationError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file is missing on storage.",
        )

    return FileResponse(
        path=str(file_path),
        media_type=document.content_type,
        filename=document.original_filename,
    )


@router.get("/documents/{document_id}/ela")
def download_document_ela(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated_user),
):
    """Serve the generated ELA heatmap PNG securely for an application document."""
    document = db.scalar(
        select(Document)
        .options(selectinload(Document.application))
        .where(Document.id == document_id)
    )
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    _authorize_application_access(document.application, current_user)

    if not document.ela_image_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="ELA heatmap is not available for this document.",
        )

    try:
        ela_path = resolve_stored_path(document.ela_image_path)
    except FileValidationError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if not ela_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="ELA heatmap file is missing on storage.",
        )

    return FileResponse(
        path=str(ela_path),
        media_type="image/png",
        filename=f"{Path(document.original_filename).stem}_ela.png",
    )


@router.post("/documents/{document_id}/verify")
def trigger_document_verification(
    document_id: int,
    request: Request,
    csrf_token: str = Form(""),
    response_format: str = Query(default="", alias="format"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_officer),
):
    """Officer trigger to re-run Feature 1 verification for a document's application."""
    require_csrf(request, csrf_token)
    document = db.scalar(
        select(Document)
        .options(
            selectinload(Document.application).selectinload(Application.documents),
            selectinload(Document.application).selectinload(Application.customer),
        )
        .where(Document.id == document_id)
    )
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    application = document.application
    tamper_result = check_documents(application.id, db=db)
    persist_tamper_result(db, application, tamper_result, actor_id=current_user.id)
    application.priority_score = compute_priority(application)
    db.commit()

    if response_format == "json" or "application/json" in (request.headers.get("accept") or ""):
        return JSONResponse(
            {
                "document_id": document.id,
                "application_id": application.id,
                "status": tamper_result["status"],
                "tamper_score": tamper_result["tamper_score"],
                "tamper_status": application.tamper_status,
                "routing_decision": tamper_result["routing_decision"],
                "scoring_mode": tamper_result["scoring_mode"],
                "flagged_metadata": tamper_result.get("flagged_metadata") or [],
                "flagged_credentials": tamper_result.get("flagged_credentials") or [],
                "ela_image_url": tamper_result["ela_image_url"],
                "reasons": tamper_result["reasons"],
            }
        )

    flash(
        request,
        (
            f"Document verification re-run for Application #{application.id}: "
            f"Tamper Score {application.tamper_score:.1f}/100 ({tamper_result['routing_decision']})."
        ),
        "warning" if tamper_result["is_suspicious"] else "info",
    )
    return RedirectResponse(url=f"/officer/applications/{application.id}", status_code=303)
