"""SQLAlchemy 2.x ORM models and status transition rules for CredVerify."""

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

USER_ROLES = ("customer", "officer", "admin")
APPLICATION_STATUSES = ("submitted", "under_review", "approved", "rejected")
SLA_STATUSES = ("on_track", "at_risk", "escalated", "breached", "completed")
TAMPER_STATUSES = ("pending", "clean", "manual_review", "verified_clean")
APPROVAL_TIERS = ("standard", "manager_review", "senior_escalation")
DOC_TYPES = ("salary_slip", "id_proof", "bank_statement", "other")

VALID_STATUS_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "submitted": ("under_review",),
    "under_review": ("approved", "rejected"),
    "approved": (),
    "rejected": (),
}


class InvalidStatusTransitionError(ValueError):
    """Raised when an application status transition violates workflow rules."""


def utc_now() -> datetime:
    """Return timezone-naive UTC datetime for SQLite/PostgreSQL compatibility."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def validate_status_transition(current_status: str, new_status: str) -> None:
    """Ensure application status transitions strictly follow the allowed state machine."""
    if new_status not in APPLICATION_STATUSES:
        raise InvalidStatusTransitionError(f"Unknown target status: '{new_status}'.")
    allowed = VALID_STATUS_TRANSITIONS.get(current_status, ())
    if new_status not in allowed:
        allowed_label = ", ".join(allowed) if allowed else "none (terminal state)"
        raise InvalidStatusTransitionError(
            f"Invalid status transition from '{current_status}' to '{new_status}'. "
            f"Allowed next statuses: {allowed_label}."
        )


class User(Base):
    """Registered customer or loan officer account."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="customer")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    applications: Mapped[list["Application"]] = relationship(
        back_populates="customer",
        foreign_keys="Application.customer_id",
        cascade="all, delete-orphan",
    )
    reviewed_applications: Mapped[list["Application"]] = relationship(
        back_populates="officer",
        foreign_keys="Application.officer_id",
    )


class Application(Base):
    """Customer loan application and future AI/SLA extension fields."""

    __tablename__ = "applications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    loan_purpose: Mapped[str] = mapped_column(String(50), nullable=False)
    amount_requested: Mapped[float] = mapped_column(Float, nullable=False)
    tenure_months: Mapped[int] = mapped_column(Integer, nullable=False)
    monthly_income: Mapped[float] = mapped_column(Float, nullable=False)
    employment_type: Mapped[str] = mapped_column(String(50), nullable=False)
    years_employed: Mapped[float] = mapped_column(Float, nullable=False)
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="submitted", index=True)

    # Extension and calculated fields (Feature 1 tamper + Feature 2 ML risk & dynamic pricing)
    interest_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    emi: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    probability_of_default: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_band: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    base_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_premium: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tenure_adjustment: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    final_interest_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    monthly_emi: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    shap_drivers_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    anomalies_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rate_breakdown_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    risk_assessed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    tamper_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tamper_status: Mapped[Optional[str]] = mapped_column(String(30), nullable=True, index=True)
    sub_scores_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tamper_reasons_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ela_image_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    ocr_extracted_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    duplicate_flags_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tamper_checked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    approval_tier: Mapped[str] = mapped_column(String(30), nullable=False, default="standard")

    # Feature 3: SLA Priority Queue fields
    priority_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True, index=True)
    sla_hours: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sla_deadline: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    sla_status: Mapped[str] = mapped_column(String(20), nullable=False, default="on_track", index=True)
    escalated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_ranked_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    officer_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    decision_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now, onupdate=utc_now
    )

    customer: Mapped["User"] = relationship(
        back_populates="applications", foreign_keys=[customer_id]
    )
    officer: Mapped[Optional["User"]] = relationship(
        back_populates="reviewed_applications", foreign_keys=[officer_id]
    )
    documents: Mapped[list["Document"]] = relationship(
        back_populates="application", cascade="all, delete-orphan"
    )
    emi_schedule: Mapped[list["EMISchedule"]] = relationship(
        back_populates="application",
        order_by="EMISchedule.month_no",
        cascade="all, delete-orphan",
    )


class Document(Base):
    """Uploaded supporting document metadata for a loan application."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    application_id: Mapped[int] = mapped_column(
        ForeignKey("applications.id"), nullable=False, index=True
    )
    doc_type: Mapped[str] = mapped_column(String(30), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(500), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    # Per-document Feature 1 tamper & ELA verification fields
    tamper_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tamper_status: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    ela_image_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    verification_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    application: Mapped["Application"] = relationship(back_populates="documents")


class EMISchedule(Base):
    """Monthly amortization schedule entry for an application."""

    __tablename__ = "emi_schedule"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    application_id: Mapped[int] = mapped_column(
        ForeignKey("applications.id"), nullable=False, index=True
    )
    month_no: Mapped[int] = mapped_column(Integer, nullable=False)
    opening_balance: Mapped[float] = mapped_column(Float, nullable=False)
    emi: Mapped[float] = mapped_column(Float, nullable=False)
    interest_part: Mapped[float] = mapped_column(Float, nullable=False)
    principal_part: Mapped[float] = mapped_column(Float, nullable=False)
    closing_balance: Mapped[float] = mapped_column(Float, nullable=False)

    application: Mapped["Application"] = relationship(back_populates="emi_schedule")


class AuditLog(Base):
    """Hash-chained immutable audit trail for security, forensics, risk, SLA, and decisions."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    actor_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    application_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("applications.id"), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    entity_type: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    entity_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    old_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    new_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    payload_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    prev_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    entry_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)

    user: Mapped[Optional["User"]] = relationship(foreign_keys=[user_id])
    actor: Mapped[Optional["User"]] = relationship(foreign_keys=[actor_id])
    application: Mapped[Optional["Application"]] = relationship(foreign_keys=[application_id])
