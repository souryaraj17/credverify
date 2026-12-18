"""Tests for loan submission, file uploads, status transitions, and access control."""

from sqlalchemy import select

from app.models import Application, AuditLog, Document, EMISchedule
from tests.conftest import extract_csrf, login_as


def _submit_sample_application(client, *, salary_file=None, id_file=None, amount="200000"):
    """Helper to submit an application through /apply."""
    page = client.get("/apply")
    assert page.status_code == 200
    token = extract_csrf(page.text)

    if salary_file is None:
        salary_file = ("salary.pdf", b"%PDF-1.4 sample salary slip", "application/pdf")
    if id_file is None:
        id_file = ("id_card.png", b"\x89PNG\r\n\x1a\n sample id", "image/png")

    return client.post(
        "/apply",
        data={
            "loan_purpose": "Education",
            "amount_requested": amount,
            "tenure_months": "24",
            "monthly_income": "65000",
            "employment_type": "Salaried",
            "years_employed": "3.5",
            "age": "28",
            "csrf_token": token,
        },
        files={
            "salary_slip": salary_file,
            "id_proof": id_file,
        },
        follow_redirects=False,
    )


def test_valid_application_submit_creates_schedule_docs_and_audits(client, seed_users, db_session_factory):
    """Valid /apply submission persists application, UUID-named docs, 24 EMI rows, and audit entries."""
    login_as(client, "alice@credverify.test", "Customer@123")
    resp = _submit_sample_application(client)
    assert resp.status_code == 303
    assert resp.headers["location"].startswith("/applications/")
    app_id = int(resp.headers["location"].split("/")[-1])

    with db_session_factory() as db:
        app_row = db.get(Application, app_id)
        assert app_row is not None
        assert app_row.status == "submitted"
        assert app_row.interest_rate is not None and 8.5 <= app_row.interest_rate <= 17.0
        assert app_row.emi is not None and app_row.emi > 0
        assert app_row.probability_of_default is not None
        assert 0.0 <= app_row.probability_of_default <= 1.0
        assert app_row.risk_score == app_row.probability_of_default
        assert app_row.risk_band in ("low", "medium", "high", "very_high")
        assert app_row.tamper_score is not None and 0.0 <= app_row.tamper_score <= 100.0
        assert app_row.tamper_status == "clean"
        assert app_row.priority_score is not None and app_row.priority_score >= 0
        assert app_row.sla_deadline is not None
        assert app_row.sla_status == "on_track"

        docs = db.scalars(select(Document).where(Document.application_id == app_id)).all()
        assert len(docs) == 2
        for doc in docs:
            assert doc.original_filename not in doc.stored_path

        schedule_rows = db.scalars(
            select(EMISchedule).where(EMISchedule.application_id == app_id)
        ).all()
        assert len(schedule_rows) == 24
        assert schedule_rows[-1].closing_balance == 0.0

        actions = set(
            db.scalars(select(AuditLog.action).where(AuditLog.application_id == app_id)).all()
        )
        assert "application_submitted" in actions
        assert "document_uploaded" in actions


def test_invalid_application_input_rejected(client, seed_users, db_session_factory):
    """Negative loan amount is rejected with HTTP 400 and creates no DB record."""
    login_as(client, "alice@credverify.test", "Customer@123")
    resp = _submit_sample_application(client, amount="-5000")
    assert resp.status_code == 400

    with db_session_factory() as db:
        assert db.scalars(select(Application)).all() == []


def test_wrong_file_type_and_oversized_file_rejected(client, seed_users):
    """Disallowed extension/MIME and files > 5 MB are rejected cleanly."""
    login_as(client, "alice@credverify.test", "Customer@123")

    bad_type = _submit_sample_application(
        client, salary_file=("script.exe", b"MZ...", "application/octet-stream")
    )
    assert bad_type.status_code == 400
    assert "unsupported file extension" in bad_type.text.lower()

    oversized = _submit_sample_application(
        client,
        salary_file=("huge.pdf", b"x" * (5 * 1024 * 1024 + 10), "application/pdf"),
    )
    assert oversized.status_code == 400
    assert "exceeds maximum allowed size" in oversized.text.lower()


def test_status_transitions_and_mandatory_decision_reason(client, seed_users, db_session_factory):
    """Direct submitted->approved fails, blank reason fails, submitted->under_review->approved works."""
    login_as(client, "alice@credverify.test", "Customer@123")
    sub_resp = _submit_sample_application(client)
    app_id = int(sub_resp.headers["location"].split("/")[-1])

    client.get("/logout")
    login_as(client, "officer@credverify.test", "Officer@123")

    detail = client.get(f"/officer/applications/{app_id}")
    assert detail.status_code == 200
    token = extract_csrf(detail.text)

    # Cannot skip under_review
    skip_resp = client.post(
        f"/officer/applications/{app_id}/decision",
        data={"decision": "approved", "reason": "Skipping review", "csrf_token": token},
        follow_redirects=False,
    )
    assert skip_resp.status_code == 400
    assert "Invalid status transition" in skip_resp.text

    # Move submitted -> under_review
    review_resp = client.post(
        f"/officer/applications/{app_id}/review",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert review_resp.status_code == 303

    # Blank reason must be rejected
    detail_review = client.get(f"/officer/applications/{app_id}")
    token2 = extract_csrf(detail_review.text)
    blank_reason_resp = client.post(
        f"/officer/applications/{app_id}/decision",
        data={"decision": "approved", "reason": "   ", "csrf_token": token2},
        follow_redirects=False,
    )
    assert blank_reason_resp.status_code == 400
    assert "mandatory" in blank_reason_resp.text.lower()

    # Valid approval succeeds
    approve_resp = client.post(
        f"/officer/applications/{app_id}/decision",
        data={"decision": "approved", "reason": "Verified income and employment.", "csrf_token": token2},
        follow_redirects=False,
    )
    assert approve_resp.status_code == 303

    with db_session_factory() as db:
        app_row = db.get(Application, app_id)
        assert app_row.status == "approved"
        assert app_row.decision_reason == "Verified income and employment."
        assert app_row.officer_id == seed_users["officer"].id

        # Terminal state cannot transition again (no decision form shown in UI, direct POST rejected)
        redecide = client.post(
            f"/officer/applications/{app_id}/decision",
            data={"decision": "rejected", "reason": "Changing mind", "csrf_token": token2},
            follow_redirects=False,
        )
        assert redecide.status_code == 400
        assert "Invalid status transition" in redecide.text


def test_customer_cannot_view_another_customers_application_or_documents(
    client, seed_users, db_session_factory
):
    """Customer B gets 403 when trying to view Customer A's application or download its documents."""
    login_as(client, "alice@credverify.test", "Customer@123")
    sub_resp = _submit_sample_application(client)
    app_id = int(sub_resp.headers["location"].split("/")[-1])

    with db_session_factory() as db:
        doc = db.scalar(select(Document).where(Document.application_id == app_id))
        assert doc is not None
        doc_id = doc.id

    client.get("/logout")
    login_as(client, "bob@credverify.test", "Customer@123")

    view_other = client.get(f"/applications/{app_id}", follow_redirects=False)
    assert view_other.status_code == 403

    dl_other = client.get(f"/documents/{doc_id}/download", follow_redirects=False)
    assert dl_other.status_code == 403

    # Officer CAN download the document
    client.get("/logout")
    login_as(client, "officer@credverify.test", "Officer@123")
    dl_officer = client.get(f"/documents/{doc_id}/download", follow_redirects=False)
    assert dl_officer.status_code == 200


def test_public_emi_calculator_and_officer_audit_and_csrf_protection(client, seed_users):
    """Public EMI calculator works without login, officer audit shows events, missing CSRF returns 403."""
    calc_get = client.get("/emi-calculator")
    assert calc_get.status_code == 200
    token = extract_csrf(calc_get.text)

    calc_post = client.post(
        "/emi-calculator",
        data={"amount": "100000", "annual_rate": "12", "tenure_months": "12", "csrf_token": token},
    )
    assert calc_post.status_code == 200
    assert "8,884.88" in calc_post.text

    # Missing CSRF token on POST is rejected
    no_csrf = client.post(
        "/emi-calculator",
        data={"amount": "100000", "annual_rate": "12", "tenure_months": "12"},
    )
    assert no_csrf.status_code == 403

    # Officer audit page lists login events
    login_as(client, "officer@credverify.test", "Officer@123")
    audit_page = client.get("/officer/audit")
    assert audit_page.status_code == 200
    assert "login" in audit_page.text

