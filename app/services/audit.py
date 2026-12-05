"""Audit logging helper for tracking security and workflow actions."""

from typing import Optional
from sqlalchemy.orm import Session

from app.models import AuditLog


def write_audit(
    db: Session,
    action: str,
    user_id: Optional[int] = None,
    application_id: Optional[int] = None,
    old_value: Optional[str] = None,
    new_value: Optional[str] = None,
) -> AuditLog:
    """Create and stage an AuditLog record in the active database session."""
    entry = AuditLog(
        user_id=user_id,
        application_id=application_id,
        action=action,
        old_value=old_value,
        new_value=new_value,
    )
    db.add(entry)
    db.flush()
    return entry
