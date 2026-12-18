"""SLA-based Priority Queue engine using heapq, deadline tracking, and escalation.

Calibrated from the BPI Challenge 2012 loan application event-log analysis
(13,087 cases; 10-day SLA target where 77.38% of FIFO-processed approvals breached).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import heapq
import math
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.models import Application, utc_now
from app.services.audit import write_audit

ACTIVE_QUEUE_STATUSES = ("submitted", "under_review")
TERMINAL_QUEUE_STATUSES = ("approved", "rejected")
SLA_STATUSES = ("on_track", "at_risk", "escalated", "breached", "completed")

# Priority weights (time left weighted most heavily per project design)
WEIGHT_URGENCY = 0.60
WEIGHT_RISK = 0.25
WEIGHT_AMOUNT = 0.15

# Reference loan amount cap (INR 25,00,000) for square-root exposure normalization
AMOUNT_REFERENCE_CAP = 2_500_000.0


@dataclass(frozen=True)
class PriorityBreakdown:
    """Explainable breakdown of an application's SLA priority score."""

    priority_score: float
    urgency_component: float
    risk_component: float
    amount_component: float
    risk_source: str
    hours_remaining: float
    sla_status: str


@dataclass(frozen=True)
class RankedApplication:
    """Single item returned from the heapq-backed SLA priority queue."""

    rank: int
    application: Application
    breakdown: PriorityBreakdown


@dataclass(order=True)
class _HeapEntry:
    """Max-heap entry (via negated priority_score) with deterministic FIFO tie-breakers."""

    neg_priority: float
    deadline_ts: float
    created_ts: float
    app_id: int
    application: Application = field(compare=False)
    breakdown: PriorityBreakdown = field(compare=False)


def compute_sla_deadline(
    created_at: datetime,
    sla_hours: Optional[float] = None,
) -> tuple[float, datetime]:
    """Return `(sla_hours, sla_deadline)` for a loan application."""
    hours = float(sla_hours if sla_hours is not None else settings.sla_default_hours)
    return hours, created_at + timedelta(hours=hours)


def ensure_application_sla_fields(
    application: Application,
    now: Optional[datetime] = None,
) -> None:
    """Populate missing `sla_hours`, `sla_deadline`, and `sla_status` on an Application."""
    current = now or utc_now()
    created = application.created_at or current
    if application.sla_hours is None:
        application.sla_hours = float(settings.sla_default_hours)
    if application.sla_deadline is None:
        _, deadline = compute_sla_deadline(created, application.sla_hours)
        application.sla_deadline = deadline
    if not application.sla_status:
        application.sla_status = classify_sla_status(
            application.status, application.sla_deadline, now=current
        )


def classify_sla_status(
    app_status: str,
    sla_deadline: Optional[datetime],
    now: Optional[datetime] = None,
) -> str:
    """Classify an application's SLA health from its workflow status and deadline."""
    if app_status in TERMINAL_QUEUE_STATUSES:
        return "completed"
    if sla_deadline is None:
        return "on_track"

    current = now or utc_now()
    hours_remaining = (sla_deadline - current).total_seconds() / 3600.0
    if hours_remaining <= 0:
        return "breached"
    if hours_remaining <= settings.sla_escalation_hours:
        return "escalated"
    if hours_remaining <= settings.sla_warning_hours:
        return "at_risk"
    return "on_track"


def format_time_remaining(
    sla_deadline: Optional[datetime],
    app_status: str,
    now: Optional[datetime] = None,
    completed_at: Optional[datetime] = None,
) -> str:
    """Human-readable remaining or overdue duration string for officer/customer UI."""
    if sla_deadline is None:
        return "No SLA set"

    if app_status in TERMINAL_QUEUE_STATUSES:
        ref = completed_at or now or utc_now()
        delta_hours = (sla_deadline - ref).total_seconds() / 3600.0
        if delta_hours >= 0:
            return "Met SLA"
        return f"Completed {abs(delta_hours):.1f}h late"

    current = now or utc_now()
    diff_seconds = (sla_deadline - current).total_seconds()
    abs_seconds = abs(diff_seconds)
    days = int(abs_seconds // 86400)
    hours = int((abs_seconds % 86400) // 3600)
    minutes = int((abs_seconds % 3600) // 60)

    if days > 0:
        span = f"{days}d {hours}h"
    elif hours > 0:
        span = f"{hours}h {minutes}m"
    else:
        span = f"{max(1, minutes)}m"

    if diff_seconds <= 0:
        return f"Overdue by {span}"
    return f"{span} left"


def _resolve_risk_component(application: Application) -> tuple[float, str]:
    """Use Feature 2 ML risk_score when available; otherwise compute deterministic income proxy."""
    if application.risk_score is not None:
        raw = float(application.risk_score)
        normalized = raw / 100.0 if raw > 1.0 else raw
        return round(min(1.0, max(0.0, normalized)), 4), "ml_model"

    annual_income = max(float(application.monthly_income) * 12.0, 1.0)
    loan_to_income = float(application.amount_requested) / annual_income
    proxy = min(0.9, max(0.1, loan_to_income / 3.0))
    return round(proxy, 4), "income_ratio_proxy"


def compute_priority_breakdown(
    application: Application,
    now: Optional[datetime] = None,
) -> PriorityBreakdown:
    """Compute SLA priority score and component breakdown for an application."""
    current = now or utc_now()
    created = application.created_at or current
    sla_hours = float(application.sla_hours or settings.sla_default_hours)
    sla_deadline = application.sla_deadline or (created + timedelta(hours=sla_hours))

    total_seconds = max((sla_deadline - created).total_seconds(), 1.0)
    remaining_seconds = (sla_deadline - current).total_seconds()
    hours_remaining = remaining_seconds / 3600.0

    if remaining_seconds > 0:
        urgency = min(1.0, max(0.0, 1.0 - (remaining_seconds / total_seconds)))
    else:
        overdue_bonus = min(0.5, abs(remaining_seconds) / total_seconds)
        urgency = 1.0 + overdue_bonus

    risk_norm, risk_source = _resolve_risk_component(application)
    amount_norm = min(
        1.0,
        math.sqrt(max(0.0, float(application.amount_requested)) / AMOUNT_REFERENCE_CAP),
    )

    tamper_boost = 0.0
    if getattr(application, "tamper_status", None) == "manual_review":
        tamper_boost = 5.0
    elif getattr(application, "duplicate_flags_json", None) not in (None, "", "[]"):
        tamper_boost = 3.0

    score = round(
        100.0
        * (
            WEIGHT_URGENCY * urgency
            + WEIGHT_RISK * risk_norm
            + WEIGHT_AMOUNT * amount_norm
        )
        + tamper_boost,
        2,
    )
    sla_status = classify_sla_status(application.status, sla_deadline, now=current)

    return PriorityBreakdown(
        priority_score=score,
        urgency_component=round(urgency, 4),
        risk_component=round(risk_norm, 4),
        amount_component=round(amount_norm, 4),
        risk_source=risk_source,
        hours_remaining=round(hours_remaining, 2),
        sla_status=sla_status,
    )


class SLAPriorityQueue:
    """Heap-backed SLA priority queue (`heapq`) for pending loan applications."""

    def __init__(self) -> None:
        self._heap: list[_HeapEntry] = []

    def __len__(self) -> int:
        return len(self._heap)

    def push(
        self,
        application: Application,
        now: Optional[datetime] = None,
    ) -> PriorityBreakdown:
        """Score and push an application onto the priority heap."""
        ensure_application_sla_fields(application, now=now)
        breakdown = compute_priority_breakdown(application, now=now)
        created = application.created_at or (now or utc_now())
        deadline = application.sla_deadline or created
        entry = _HeapEntry(
            neg_priority=-breakdown.priority_score,
            deadline_ts=deadline.timestamp(),
            created_ts=created.timestamp(),
            app_id=application.id or 0,
            application=application,
            breakdown=breakdown,
        )
        heapq.heappush(self._heap, entry)
        return breakdown

    def pop(self) -> RankedApplication:
        """Pop the highest-priority application from the heap."""
        entry = heapq.heappop(self._heap)
        return RankedApplication(
            rank=1,
            application=entry.application,
            breakdown=entry.breakdown,
        )

    def drain_ranked(self) -> list[RankedApplication]:
        """Drain the heap into a ranked list from highest to lowest priority."""
        ranked: list[RankedApplication] = []
        rank = 1
        while self._heap:
            entry = heapq.heappop(self._heap)
            ranked.append(
                RankedApplication(
                    rank=rank,
                    application=entry.application,
                    breakdown=entry.breakdown,
                )
            )
            rank += 1
        return ranked

    @classmethod
    def rank_applications(
        cls,
        applications: list[Application],
        now: Optional[datetime] = None,
    ) -> list[RankedApplication]:
        """Build a heap from `applications` and return them in priority order."""
        queue = cls()
        for app in applications:
            queue.push(app, now=now)
        return queue.drain_ranked()


def rerank_pending_applications(
    db: Session,
    now: Optional[datetime] = None,
    actor_user_id: Optional[int] = None,
) -> dict[str, Any]:
    """Re-score all pending applications, flag near-breach escalations, and persist updates."""
    current = now or utc_now()

    pending = list(
        db.scalars(
            select(Application)
            .options(selectinload(Application.customer))
            .where(Application.status.in_(ACTIVE_QUEUE_STATUSES))
        ).all()
    )

    newly_escalated_ids: list[int] = []
    newly_breached_ids: list[int] = []
    escalated_count = 0
    breached_count = 0

    for app in pending:
        prev_sla_status = app.sla_status or "on_track"
        ensure_application_sla_fields(app, now=current)
        breakdown = compute_priority_breakdown(app, now=current)

        app.priority_score = breakdown.priority_score
        app.sla_status = breakdown.sla_status
        app.last_ranked_at = current

        if breakdown.sla_status == "escalated":
            escalated_count += 1
            if prev_sla_status != "escalated" or app.escalated_at is None:
                app.escalated_at = app.escalated_at or current
                newly_escalated_ids.append(app.id)
                write_audit(
                    db,
                    action="sla_escalated",
                    user_id=actor_user_id,
                    application_id=app.id,
                    old_value=prev_sla_status,
                    new_value=(
                        f"sla_status=escalated;priority_score={breakdown.priority_score:.2f};"
                        f"hours_remaining={breakdown.hours_remaining:.2f}"
                    ),
                )
        elif breakdown.sla_status == "breached":
            breached_count += 1
            if getattr(app, "approval_tier", "standard") == "standard":
                app.approval_tier = "senior_escalation"
            if prev_sla_status != "breached" or app.escalated_at is None:
                app.escalated_at = app.escalated_at or current
                newly_breached_ids.append(app.id)
                write_audit(
                    db,
                    action="sla_breached",
                    user_id=actor_user_id,
                    application_id=app.id,
                    old_value=prev_sla_status,
                    new_value=(
                        f"sla_status=breached;priority_score={breakdown.priority_score:.2f};"
                        f"hours_remaining={breakdown.hours_remaining:.2f}"
                    ),
                )

    # Ensure terminal records carry 'completed' SLA status
    terminal = list(
        db.scalars(
            select(Application).where(
                Application.status.in_(TERMINAL_QUEUE_STATUSES),
                Application.sla_status != "completed",
            )
        ).all()
    )
    for app in terminal:
        ensure_application_sla_fields(app, now=current)
        app.sla_status = "completed"
        app.last_ranked_at = current

    db.commit()

    return {
        "ranked_count": len(pending),
        "escalated_count": escalated_count,
        "breached_count": breached_count,
        "newly_escalated_ids": newly_escalated_ids,
        "newly_breached_ids": newly_breached_ids,
        "ranked_at": current,
    }
