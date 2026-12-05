"""Tests for registration, login, role enforcement, and officer access protection."""

from sqlalchemy import select

from app.models import AuditLog, User
from tests.conftest import extract_csrf, login_as


def test_register_creates_customer_and_ignores_role_tampering(client, db_session_factory):
    """Public registration always assigns role='customer' and records an audit entry."""
    page = client.get("/register")
    assert page.status_code == 200
    token = extract_csrf(page.text)

    resp = client.post(
        "/register",
        data={
            "full_name": "New Applicant",
            "email": "newuser@credverify.test",
            "password": "Password123",
            "confirm_password": "Password123",
            "role": "officer",  # Attempted privilege escalation must be ignored
            "csrf_token": token,
        },
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/login"

    with db_session_factory() as db:
        user = db.scalar(select(User).where(User.email == "newuser@credverify.test"))
        assert user is not None
        assert user.role == "customer"
        assert user.password_hash != "Password123"
        audit = db.scalar(
            select(AuditLog).where(AuditLog.user_id == user.id, AuditLog.action == "register")
        )
        assert audit is not None


def test_login_valid_and_wrong_password_rejected(client, seed_users):
    """Valid login redirects to role home; wrong password returns 401."""
    page = client.get("/login")
    token = extract_csrf(page.text)

    bad_resp = client.post(
        "/login",
        data={"email": "alice@credverify.test", "password": "WrongPassword", "csrf_token": token},
        follow_redirects=False,
    )
    assert bad_resp.status_code == 401
    assert "Invalid email or password" in bad_resp.text

    good_resp = client.post(
        "/login",
        data={"email": "alice@credverify.test", "password": "Customer@123", "csrf_token": token},
        follow_redirects=False,
    )
    assert good_resp.status_code == 303
    assert good_resp.headers["location"] == "/dashboard"


def test_customer_cannot_open_officer_pages(client, seed_users):
    """Logged-in customer receives 403 Forbidden on officer queue and audit pages."""
    login_as(client, "alice@credverify.test", "Customer@123")

    queue_resp = client.get("/officer/applications", follow_redirects=False)
    assert queue_resp.status_code == 403

    audit_resp = client.get("/officer/audit", follow_redirects=False)
    assert audit_resp.status_code == 403


def test_officer_login_redirects_to_queue(client, seed_users):
    """Officer logs in to /officer/applications and cannot open customer-only /apply."""
    login_as(client, "officer@credverify.test", "Officer@123")

    queue_resp = client.get("/officer/applications")
    assert queue_resp.status_code == 200

    apply_resp = client.get("/apply", follow_redirects=False)
    assert apply_resp.status_code == 403
