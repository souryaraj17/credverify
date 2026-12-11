"""Tests for Feature 3 SLA Priority Queue, escalation scheduler, and Feature 2 readiness."""

from datetime import datetime, timedelta
from sqlalchemy import create_engine, inspect, select, text

from app.config import settings
from app.database import ensure_schema_extensions
from app.models import Application, AuditLog, utc_now
from app.services.extensions import (
    compute_priority,
    get_interest_rate,
    get_interest_rate_breakdown,
)
from app.services.scheduler import (
    get_scheduler_status,
    run_sla_rerank_job,
    start_sla_scheduler,
    stop_sla_scheduler,
)
from app.services.sla_queue import (
    SLAPriorityQueue,
    classify_sla_status,
    compute_priority_breakdown,
    rerank_pending_applications,
)
from tests.conftest import extract_csrf, login_as


def _make_app(
    app_id: int,
    customer_id: int,
    *,
    created_at: datetime,
    sla_hours: float = 240.0,
    amount: float = 500_000.0,
    monthly_income: float = 60_000.0,
    risk_score=None,
    status: str = "submitted",
) -> Application:
    return Application(
        id=app_id,
        customer_id=customer_id,
        loan_purpose="Personal",
        amount_requested=amount,
        tenure_months=24,
        monthly_income=monthly_income,
        employment_type="Salaried",
        years_employed=3.0,
        age=29,
        status=status,
        risk_score=risk_score,
        sla_hours=sla_hours,
        sla_deadline=created_at + timedelta(hours=sla_hours),
        created_at=created_at,
        updated_at=created_at,
    )


def test_priority_weights_urgency_heaviest_and_heap_ranks_correctly():
    """Near-deadline and breached apps outrank fresh apps even with smaller amounts."""
    now = datetime(2026, 5, 10, 12, 0, 0)
    fresh_large = _make_app(
        1, 1, created_at=now - timedelta(hours=2), amount=2_000_000.0
    )
    near_deadline_small = _make_app(
        2, 1, created_at=now - timedelta(hours=230), amount=200_000.0
    )
    breached_medium = _make_app(
        3, 1, created_at=now - timedelta(hours=260), amount=400_000.0
    )

    ranked = SLAPriorityQueue.rank_applications(
        [fresh_large, near_deadline_small, breached_medium], now=now
    )
    assert [r.application.id for r in ranked] == [3, 2, 1]
    assert ranked[0].breakdown.sla_status == "breached"
    assert ranked[1].breakdown.sla_status == "escalated"
    assert ranked[2].breakdown.sla_status == "on_track"


def test_feature2_dynamic_interest_hooks_and_ml_risk_integration():
    """Feature 2 stub preserves 11% base rate while SLA scorer consumes ML risk_score when present."""
    assert get_interest_rate(None, 24) == settings.default_annual_rate
    breakdown = get_interest_rate_breakdown(None, 24)
    assert breakdown["base_rate"] == settings.default_annual_rate
    assert breakdown["is_dynamic"] is False
    assert breakdown["risk_band"] == "pending_ml"

    now = datetime(2026, 5, 10, 12, 0, 0)
    low_risk = _make_app(
        10, 1, created_at=now - timedelta(hours=100), amount=500_000.0, risk_score=0.12
    )
    high_risk = _make_app(
        11, 1, created_at=now - timedelta(hours=100), amount=500_000.0, risk_score=0.88
    )

    bd_low = compute_priority_breakdown(low_risk, now=now)
    bd_high = compute_priority_breakdown(high_risk, now=now)
    assert bd_low.risk_source == "ml_model"
    assert bd_high.risk_source == "ml_model"
    assert bd_high.priority_score > bd_low.priority_score
    assert compute_priority(high_risk, now=now) == bd_high.priority_score


def test_rerank_flags_escalations_and_avoids_duplicate_audit_logs(
    db_session_factory, seed_users
):
    """rerank_pending_applications escalates near-breach/breached items once per state."""
    now = datetime(2026, 5, 10, 12, 0, 0)
    cust_id = seed_users["alice"].id

    with db_session_factory() as db:
        on_track = _make_app(1, cust_id, created_at=now - timedelta(hours=10))
        at_risk = _make_app(2, cust_id, created_at=now - timedelta(hours=190))
        escalated = _make_app(3, cust_id, created_at=now - timedelta(hours=225))
        breached = _make_app(4, cust_id, created_at=now - timedelta(hours=250))
        approved = _make_app(
            5, cust_id, created_at=now - timedelta(hours=250), status="approved"
        )
        db.add_all([on_track, at_risk, escalated, breached, approved])
        db.commit()

        first = rerank_pending_applications(db, now=now)
        assert first["ranked_count"] == 4
        assert first["escalated_count"] == 1
        assert first["breached_count"] == 1
        assert first["newly_escalated_ids"] == [3]
        assert first["newly_breached_ids"] == [4]

        # Second run at same/slightly later time must NOT emit duplicate escalation audit rows
        second = rerank_pending_applications(db, now=now + timedelta(minutes=5))
        assert second["newly_escalated_ids"] == []
        assert second["newly_breached_ids"] == []

        audit_actions = db.scalars(
            select(AuditLog.action).where(AuditLog.action.in_(["sla_escalated", "sla_breached"]))
        ).all()
        assert len(audit_actions) == 2

        approved_row = db.get(Application, 5)
        assert approved_row.sla_status == "completed"


def test_officer_queue_priority_vs_fifo_and_manual_rerank(
    client, db_session_factory, seed_users
):
    """Officer queue defaults to SLA priority order, supports FIFO toggle and manual rerank."""
    now = utc_now()
    cust_id = seed_users["alice"].id

    with db_session_factory() as db:
        # Older application with lots of time? No, make newer app with tighter SLA (escalated)
        # vs older app? Actually: App 1 created 20h ago (240h SLA -> 220h left, on_track),
        # App 2 created 10h ago with 20h SLA -> 10h left (escalated)!
        older_on_track = _make_app(
            101, cust_id, created_at=now - timedelta(hours=20), sla_hours=240.0, amount=100_000.0
        )
        newer_escalated = _make_app(
            102, cust_id, created_at=now - timedelta(hours=10), sla_hours=20.0, amount=800_000.0
        )
        db.add_all([older_on_track, newer_escalated])
        db.commit()

    login_as(client, "officer@credverify.test", "Officer@123")

    priority_page = client.get("/officer/applications?sort=priority")
    assert priority_page.status_code == 200
    pos_102 = priority_page.text.index("#102")
    pos_101 = priority_page.text.index("#101")
    assert pos_102 < pos_101

    fifo_page = client.get("/officer/applications?sort=fifo")
    assert fifo_page.status_code == 200
    assert fifo_page.text.index("#101") < fifo_page.text.index("#102")

    # JSON live-refresh endpoint
    json_resp = client.get("/officer/applications/queue-data")
    assert json_resp.status_code == 200
    payload = json_resp.json()
    assert [item["id"] for item in payload["applications"]] == [102, 101]
    assert payload["summary_counts"]["escalated"] == 1

    # Manual re-rank endpoint
    token = extract_csrf(priority_page.text)
    rerank_resp = client.post(
        "/officer/applications/rerank",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert rerank_resp.status_code == 303

    # Detail page renders SLA breakdown
    detail_resp = client.get("/officer/applications/102")
    assert detail_resp.status_code == 200
    assert "SLA Priority Score" in detail_resp.text
    assert "Escalated" in detail_resp.text

    # Customer cannot access officer queue-data or rerank
    client.get("/logout")
    login_as(client, "alice@credverify.test", "Customer@123")
    assert client.get("/officer/applications/queue-data", follow_redirects=False).status_code == 403


def test_scheduler_job_and_schema_migration(db_session_factory, seed_users, tmp_path, monkeypatch):
    """Scheduler job updates DB priority scores and schema migration upgrades legacy DBs."""
    now = utc_now()
    cust_id = seed_users["alice"].id
    with db_session_factory() as db:
        db.add(_make_app(201, cust_id, created_at=now - timedelta(hours=220)))
        db.commit()

    summary = run_sla_rerank_job(session_factory=db_session_factory)
    assert summary["ranked_count"] == 1
    assert summary["escalated_count"] == 1

    monkeypatch.setattr(settings, "sla_scheduler_enabled", True)
    monkeypatch.setattr(settings, "sla_rerank_interval_seconds", 300)
    sched = start_sla_scheduler(session_factory=db_session_factory)
    try:
        assert sched is not None and sched.running
        status = get_scheduler_status()
        assert status["running"] is True
        assert status["last_summary"]["ranked_count"] == 1
    finally:
        stop_sla_scheduler()
    assert get_scheduler_status()["running"] is False

    # Verify ensure_schema_extensions adds missing columns to a legacy applications table
    legacy_db = tmp_path / "legacy.db"
    legacy_engine = create_engine(f"sqlite:///{legacy_db}", future=True)
    with legacy_engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE applications ("
                "id INTEGER PRIMARY KEY, "
                "customer_id INTEGER NOT NULL, "
                "status VARCHAR(20) NOT NULL)"
            )
        )
    ensure_schema_extensions(legacy_engine)
    cols = {c["name"] for c in inspect(legacy_engine).get_columns("applications")}
    assert {"sla_hours", "sla_deadline", "sla_status", "escalated_at", "last_ranked_at", "risk_band"}.issubset(cols)
    legacy_engine.dispose()

    # Sanity check classify_sla_status for completed
    assert classify_sla_status("rejected", now - timedelta(hours=5), now=now) == "completed"
