"""SHA-256 hash-chained audit logging and chain integrity verification."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import AuditLog, utc_now

GENESIS_HASH = "0" * 64


def compute_entry_hash(
    prev_hash: str,
    timestamp_iso: str,
    action: str,
    entity_id: Optional[int],
    payload_json: str,
) -> str:
    """Compute SHA-256 digest of `prev_hash + timestamp + action + entity_id + payload_json`."""
    entity_part = "" if entity_id is None else str(entity_id)
    canonical = f"{prev_hash}{timestamp_iso}{action}{entity_part}{payload_json}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _canonical_payload(payload: Optional[dict[str, Any]]) -> str:
    return json.dumps(payload or {}, sort_keys=True, separators=(",", ":"), default=str)


def log_audit_event(
    db: Session,
    *,
    action: str,
    actor_id: Optional[int] = None,
    entity_type: Optional[str] = None,
    entity_id: Optional[int] = None,
    payload: Optional[dict[str, Any]] = None,
    application_id: Optional[int] = None,
    old_value: Optional[str] = None,
    new_value: Optional[str] = None,
    timestamp: Optional[datetime] = None,
) -> AuditLog:
    """Append a tamper-evident SHA-256 hash-chained entry to `audit_log`."""
    last_entry = db.scalar(select(AuditLog).order_by(AuditLog.id.desc()).limit(1))
    prev_hash = (
        last_entry.entry_hash
        if last_entry is not None and last_entry.entry_hash
        else GENESIS_HASH
    )

    ts = (timestamp or utc_now()).replace(tzinfo=None)
    ts_iso = ts.isoformat(timespec="microseconds")

    resolved_entity_type = entity_type or (
        "application" if application_id is not None else ("user" if actor_id is not None else "system")
    )
    resolved_entity_id = entity_id if entity_id is not None else (
        application_id if application_id is not None else actor_id
    )

    payload_dict: dict[str, Any] = dict(payload or {})
    if old_value is not None and "old_value" not in payload_dict:
        payload_dict["old_value"] = old_value
    if new_value is not None and "new_value" not in payload_dict:
        payload_dict["new_value"] = new_value

    payload_str = _canonical_payload(payload_dict)
    entry_hash = compute_entry_hash(
        prev_hash, ts_iso, action, resolved_entity_id, payload_str
    )

    entry = AuditLog(
        user_id=actor_id,
        actor_id=actor_id,
        application_id=application_id,
        action=action,
        entity_type=resolved_entity_type,
        entity_id=resolved_entity_id,
        old_value=old_value,
        new_value=new_value,
        payload_json=payload_str,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
        timestamp=ts,
        created_at=ts,
    )
    db.add(entry)
    db.flush()
    return entry


def write_audit(
    db: Session,
    action: str,
    user_id: Optional[int] = None,
    application_id: Optional[int] = None,
    old_value: Optional[str] = None,
    new_value: Optional[str] = None,
) -> AuditLog:
    """Backward-compatible wrapper delegating all workflow logs to `log_audit_event`."""
    return log_audit_event(
        db,
        action=action,
        actor_id=user_id,
        application_id=application_id,
        old_value=old_value,
        new_value=new_value,
    )


def verify_audit_chain(db: Session) -> dict[str, Any]:
    """Recompute the entire SHA-256 audit hash chain in order and detect any tampering."""
    entries = list(db.scalars(select(AuditLog).order_by(AuditLog.id.asc())).all())
    total_entries = len(entries)
    expected_prev = GENESIS_HASH

    for entry in entries:
        if not entry.entry_hash or not entry.prev_hash:
            return {
                "valid": False,
                "total_entries": total_entries,
                "broken_at_id": entry.id,
                "reason": f"Audit entry #{entry.id} is missing hash-chain metadata.",
            }

        if entry.prev_hash != expected_prev:
            return {
                "valid": False,
                "total_entries": total_entries,
                "broken_at_id": entry.id,
                "reason": f"Previous hash mismatch at audit entry #{entry.id}.",
            }

        ts = entry.timestamp or entry.created_at
        ts_iso = ts.replace(tzinfo=None).isoformat(timespec="microseconds") if ts else ""
        payload_str = entry.payload_json if entry.payload_json is not None else "{}"
        recomputed = compute_entry_hash(
            entry.prev_hash,
            ts_iso,
            entry.action,
            entry.entity_id,
            payload_str,
        )
        if entry.entry_hash != recomputed:
            return {
                "valid": False,
                "total_entries": total_entries,
                "broken_at_id": entry.id,
                "reason": f"Content hash mismatch at audit entry #{entry.id} (record was modified).",
            }
        expected_prev = entry.entry_hash

    return {
        "valid": True,
        "total_entries": total_entries,
        "broken_at_id": None,
        "reason": None,
    }
