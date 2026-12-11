"""Pytest fixtures for isolated database, uploads directory, and TestClient."""

from pathlib import Path
import re
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import create_app
from app.models import User
from app.security import hash_password

CSRF_INPUT_RE = re.compile(r'name="csrf_token"\s+value="([^"]+)"')


@pytest.fixture()
def db_session_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated SQLite database and upload directory for each test."""
    db_path = tmp_path / "test_credverify.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Point settings.upload_dir to tmp_path so tests never pollute project uploads/
    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    # Keep background APScheduler disabled in unit tests unless explicitly tested
    monkeypatch.setattr(settings, "sla_scheduler_enabled", False)

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    TestingSessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=engine)
    yield TestingSessionLocal
    engine.dispose()


@pytest.fixture()
def client(db_session_factory) -> TestClient:
    """Return a FastAPI TestClient wired to the isolated test database."""
    app = create_app()

    def _override_get_db():
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def seed_users(db_session_factory) -> dict[str, User]:
    """Create one officer and two customer users for access-control and workflow tests."""
    with db_session_factory() as db:
        officer = User(
            full_name="Officer Priya",
            email="officer@credverify.test",
            password_hash=hash_password("Officer@123"),
            role="officer",
        )
        cust_a = User(
            full_name="Customer Alice",
            email="alice@credverify.test",
            password_hash=hash_password("Customer@123"),
            role="customer",
        )
        cust_b = User(
            full_name="Customer Bob",
            email="bob@credverify.test",
            password_hash=hash_password("Customer@123"),
            role="customer",
        )
        db.add_all([officer, cust_a, cust_b])
        db.commit()
        db.refresh(officer)
        db.refresh(cust_a)
        db.refresh(cust_b)
        return {"officer": officer, "alice": cust_a, "bob": cust_b}


def extract_csrf(html: str) -> str:
    """Extract the hidden CSRF token from an HTML form response."""
    match = CSRF_INPUT_RE.search(html)
    assert match is not None, "Expected csrf_token hidden input in HTML form."
    return match.group(1)


def login_as(client: TestClient, email: str, password: str) -> None:
    """Log in via /login using a valid CSRF token."""
    page = client.get("/login")
    token = extract_csrf(page.text)
    resp = client.post(
        "/login",
        data={"email": email, "password": password, "csrf_token": token},
        follow_redirects=False,
    )
    assert resp.status_code == 303
