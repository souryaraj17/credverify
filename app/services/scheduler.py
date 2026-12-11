"""APScheduler background job for live SLA priority re-ranking and breach escalation."""

from __future__ import annotations

from datetime import datetime
import logging
from threading import Lock
from typing import Any, Callable, Optional

from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.services.sla_queue import rerank_pending_applications

logger = logging.getLogger(__name__)

_scheduler_lock = Lock()
_scheduler: Optional[BackgroundScheduler] = None
_last_run_at: Optional[datetime] = None
_last_summary: Optional[dict[str, Any]] = None


def run_sla_rerank_job(
    session_factory: Callable[[], Session] = SessionLocal,
) -> dict[str, Any]:
    """Execute one SLA re-ranking and escalation pass against the database."""
    global _last_run_at, _last_summary
    with session_factory() as db:
        summary = rerank_pending_applications(db)
    _last_run_at = summary["ranked_at"]
    _last_summary = summary
    return summary


def start_sla_scheduler(
    session_factory: Callable[[], Session] = SessionLocal,
) -> Optional[BackgroundScheduler]:
    """Start the APScheduler BackgroundScheduler if enabled in settings."""
    global _scheduler
    if not settings.sla_scheduler_enabled:
        return None

    with _scheduler_lock:
        if _scheduler is not None and _scheduler.running:
            return _scheduler

        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            run_sla_rerank_job,
            trigger="interval",
            seconds=settings.sla_rerank_interval_seconds,
            id="sla_priority_rerank",
            replace_existing=True,
            kwargs={"session_factory": session_factory},
        )
        scheduler.start()
        _scheduler = scheduler
        logger.info(
            "SLA priority scheduler started (interval=%ss).",
            settings.sla_rerank_interval_seconds,
        )
        return _scheduler


def stop_sla_scheduler() -> None:
    """Shut down the active APScheduler instance cleanly."""
    global _scheduler
    with _scheduler_lock:
        if _scheduler is not None:
            if _scheduler.running:
                _scheduler.shutdown(wait=False)
            _scheduler = None


def get_scheduler_status() -> dict[str, Any]:
    """Return current scheduler state and last re-ranking summary for the UI."""
    running = _scheduler is not None and _scheduler.running
    return {
        "enabled": settings.sla_scheduler_enabled,
        "running": running,
        "interval_seconds": settings.sla_rerank_interval_seconds,
        "last_run_at": _last_run_at,
        "last_summary": _last_summary,
    }
