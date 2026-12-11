"""Application settings loaded from environment variables."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass
class Settings:
    """Application configuration."""

    app_name: str
    database_url: str
    secret_key: str
    default_annual_rate: float
    upload_dir: Path
    max_upload_mb: int
    session_cookie_https_only: bool
    sla_default_hours: float
    sla_warning_hours: float
    sla_escalation_hours: float
    sla_rerank_interval_seconds: int
    sla_scheduler_enabled: bool

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    """Read settings from environment variables with safe defaults."""
    raw_upload_dir = os.getenv("UPLOAD_DIR", "uploads")
    upload_path = Path(raw_upload_dir)
    if not upload_path.is_absolute():
        upload_path = BASE_DIR / upload_path

    return Settings(
        app_name=os.getenv("APP_NAME", "CredVerify"),
        database_url=os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'credverify.db'}"),
        secret_key=os.getenv("SECRET_KEY", "dev-insecure-secret-key-change-in-prod"),
        default_annual_rate=float(os.getenv("DEFAULT_ANNUAL_RATE", "11.0")),
        upload_dir=upload_path,
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "5")),
        session_cookie_https_only=os.getenv("SESSION_COOKIE_HTTPS_ONLY", "false").lower() == "true",
        sla_default_hours=float(os.getenv("SLA_DEFAULT_HOURS", "240.0")),
        sla_warning_hours=float(os.getenv("SLA_WARNING_HOURS", "72.0")),
        sla_escalation_hours=float(os.getenv("SLA_ESCALATION_HOURS", "24.0")),
        sla_rerank_interval_seconds=int(os.getenv("SLA_RERANK_INTERVAL_SECONDS", "60")),
        sla_scheduler_enabled=os.getenv("SLA_SCHEDULER_ENABLED", "true").lower() == "true",
    )


settings = get_settings()
