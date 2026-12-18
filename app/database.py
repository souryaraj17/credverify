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
    "tamper_status": "VARCHAR(30)",
    "sub_scores_json": "TEXT",
    "tamper_reasons_json": "TEXT",
    "ela_image_path": "VARCHAR(500)",
    "ocr_extracted_json": "TEXT",
    "duplicate_flags_json": "TEXT",
    "tamper_checked_at": "DATETIME",
    "approval_tier": "VARCHAR(30) NOT NULL DEFAULT 'standard'",
}

_DOCUMENT_EXTRA_COLUMNS: dict[str, str] = {
    "tamper_score": "FLOAT",
    "tamper_status": "VARCHAR(30)",
    "ela_image_path": "VARCHAR(500)",
    "verification_json": "TEXT",
}

_AUDIT_LOG_EXTRA_COLUMNS: dict[str, str] = {
    "actor_id": "INTEGER",
    "entity_type": "VARCHAR(40)",
    "entity_id": "INTEGER",
    "payload_json": "TEXT",
    "prev_hash": "VARCHAR(64)",
    "entry_hash": "VARCHAR(64)",
    "timestamp": "DATETIME",
}


def ensure_schema_extensions(target_engine=None) -> None:
    """Safely add Feature 1, 2, 3, and hash-chain audit columns to pre-existing databases."""
    eng = target_engine or engine
    inspector = inspect(eng)
    table_names = set(inspector.get_table_names())

    table_column_map = {
        "applications": _APPLICATION_EXTRA_COLUMNS,
        "documents": _DOCUMENT_EXTRA_COLUMNS,
        "audit_log": _AUDIT_LOG_EXTRA_COLUMNS,
    }

    statements: list[str] = []
    for table_name, expected_cols in table_column_map.items():
        if table_name not in table_names:
            continue
        existing = {col["name"] for col in inspector.get_columns(table_name)}
        for col_name, col_ddl in expected_cols.items():
            if col_name not in existing:
                statements.append(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}")

    if not statements:
        return

    with eng.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
