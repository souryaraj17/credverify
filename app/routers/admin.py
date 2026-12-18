"""Admin endpoints for SHA-256 audit hash-chain verification and integrity dashboard."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.models import AuditLog, User
from app.security import require_admin
from app.services.audit import verify_audit_chain
from app.templating import render_template

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/audit-log/verify")
def verify_audit_log_endpoint(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """Admin-only endpoint verifying the entire SHA-256 audit hash chain in order."""
    _ = current_user
    result = verify_audit_chain(db)
    return JSONResponse(
        {
            "valid": result["valid"],
            "total_entries": result["total_entries"],
            "broken_at_id": result["broken_at_id"],
            "reason": result["reason"],
        }
    )


@router.get("/integrity")
def admin_integrity_page(
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """Admin integrity console showing recent hash-chained audit logs and live verification."""
    entries = list(
        db.scalars(
            select(AuditLog)
            .options(selectinload(AuditLog.user), selectinload(AuditLog.actor))
            .order_by(AuditLog.id.desc())
            .limit(100)
        ).all()
    )
    chain_status = verify_audit_chain(db)
    return render_template(
        request,
        "admin_integrity.html",
        context={
            "entries": entries,
            "chain_status": chain_status,
        },
        current_user=current_user,
    )
