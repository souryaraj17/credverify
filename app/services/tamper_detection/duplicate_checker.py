"""Fuzzy duplicate-application detection using rapidfuzz."""

from __future__ import annotations

import json
from typing import Any, Optional

from rapidfuzz import fuzz
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models import Application


def check_duplicate_applications(
    db: Optional[Session],
    *,
    application_id: Optional[int],
    applicant_name: str,
    applicant_email: str,
    customer_id: Optional[int] = None,
    loan_purpose: Optional[str] = None,
    amount_requested: Optional[float] = None,
    extracted_id_number: Optional[str] = None,
    extracted_dob: Optional[str] = None,
    name_threshold: float = 85.0,
) -> list[dict[str, Any]]:
    """Compare applicant identity and extracted document IDs against existing applications."""
    if db is None:
        return []

    stmt = select(Application).options(selectinload(Application.customer))
    if application_id is not None:
        stmt = stmt.where(Application.id != application_id)

    candidates = list(db.scalars(stmt).all())
    matches: list[dict[str, Any]] = []
    clean_name = (applicant_name or "").strip().lower()
    clean_email = (applicant_email or "").strip().lower()
    clean_id = (extracted_id_number or "").strip().upper()

    for other in candidates:
        other_user = other.customer
        other_name = (other_user.full_name if other_user else "").strip().lower()
        other_email = (other_user.email if other_user else "").strip().lower()

        name_sim = float(fuzz.token_sort_ratio(clean_name, other_name)) if (clean_name and other_name) else 0.0
        email_sim = float(fuzz.ratio(clean_email, other_email)) if (clean_email and other_email) else 0.0

        other_id_num = None
        other_dob = None
        if getattr(other, "ocr_extracted_json", None):
            try:
                ocr_payload = json.loads(other.ocr_extracted_json)
                if isinstance(ocr_payload, dict):
                    other_id_num = str(ocr_payload.get("id_number") or "").strip().upper() or None
                    other_dob = str(ocr_payload.get("dob") or "").strip() or None
            except ValueError:
                pass

        match_reasons: list[str] = []
        severity = 0.0

        if clean_id and other_id_num:
            id_sim = float(fuzz.ratio(clean_id, other_id_num))
            if id_sim >= 90.0:
                match_reasons.append(f"Matching ID/PAN ({other_id_num}, {id_sim:.0f}% match)")
                severity = max(severity, id_sim)

        if name_sim >= name_threshold and (customer_id is None or other.customer_id != customer_id):
            if email_sim >= 85.0 or (extracted_dob and other_dob and extracted_dob == other_dob):
                match_reasons.append(
                    f"Similar applicant name ({name_sim:.0f}%) across different account"
                )
                severity = max(severity, name_sim)
            elif amount_requested and abs(other.amount_requested - amount_requested) / max(amount_requested, 1.0) <= 0.05:
                match_reasons.append(
                    f"Similar name ({name_sim:.0f}%) and near-identical loan amount"
                )
                severity = max(severity, 82.0)

        # Same customer submitting duplicate concurrent pending request with same purpose & amount
        if (
            customer_id is not None
            and other.customer_id == customer_id
            and other.status in ("submitted", "under_review")
            and loan_purpose
            and other.loan_purpose == loan_purpose
            and amount_requested
            and abs(other.amount_requested - amount_requested) / max(amount_requested, 1.0) <= 0.05
        ):
            match_reasons.append(
                f"Active duplicate {loan_purpose} application (#{other.id}) for similar amount"
            )
            severity = max(severity, 90.0)

        if match_reasons:
            matches.append(
                {
                    "application_id": other.id,
                    "customer_name": other_user.full_name if other_user else "Unknown",
                    "customer_email": other_user.email if other_user else "",
                    "status": other.status,
                    "name_similarity": round(name_sim, 1),
                    "confidence": round(severity, 1),
                    "reasons": match_reasons,
                }
            )

    matches.sort(key=lambda m: m["confidence"], reverse=True)
    return matches
