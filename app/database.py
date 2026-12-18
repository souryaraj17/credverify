"""SQLAlchemy 2.x database engine, session factory, and declarative base."""

from collections.abc import Generator
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


def _build_engine(database_url: str):
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    connect_args = {}
    if database_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}

    engine = create_engine(database_url, connect_args=connect_args, future=True)

    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


engine = _build_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """Base class for all ORM models."""


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request and ensure cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


_APPLICATION_EXTRA_COLUMNS: dict[str, str] = {
    "probability_of_default": "FLOAT",
    "risk_band": "VARCHAR(20)",
    "base_rate": "FLOAT",
    "risk_premium": "FLOAT",
    "tenure_adjustment": "FLOAT",
    "final_interest_rate": "FLOAT",
    "monthly_emi": "FLOAT",
    "shap_drivers_json": "TEXT",
    "anomalies_json": "TEXT",
    "rate_breakdown_json": "TEXT",
    "model_version": "VARCHAR(80)",
    "risk_assessed_at": "DATETIME",
    "sla_hours": "FLOAT",
    "sla_deadline": "DATETIME",
    "sla_status": "VARCHAR(20) NOT NULL DEFAULT 'on_track'",
    "escalated_at": "DATETIME",
    "last_ranked_at": "DATETIME",
}


def ensure_schema_extensions(target_engine=None) -> None:
    """Safely add SLA and Feature-2 extension columns to pre-existing databases."""
    eng = target_engine or engine
    inspector = inspect(eng)
    if "applications" not in inspector.get_table_names():
        return

    existing_cols = {col["name"] for col in inspector.get_columns("applications")}
    missing = [
        (name, ddl) for name, ddl in _APPLICATION_EXTRA_COLUMNS.items() if name not in existing_cols
    ]
    if not missing:
        return

    with eng.begin() as conn:
        for col_name, col_ddl in missing:
            conn.execute(text(f"ALTER TABLE applications ADD COLUMN {col_name} {col_ddl}"))
