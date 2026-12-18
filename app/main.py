"""FastAPI application factory, middleware, static mount, and router registration."""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.config import settings
from app.database import Base, engine, ensure_schema_extensions
from app.routers import admin, auth, customer, officer, risk_api
from app.services.risk_engine.predictor import preload_risk_predictor
from app.services.scheduler import start_sla_scheduler, stop_sla_scheduler

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database tables, upload directory, ML risk predictor, and SLA scheduler on startup."""
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    ensure_schema_extensions(engine)
    preload_risk_predictor()
    start_sla_scheduler()
    try:
        yield
    finally:
        stop_sla_scheduler()


def create_app() -> FastAPI:
    """Construct and configure the CredVerify FastAPI application."""
    application = FastAPI(
        title="CredVerify",
        description="AI-Assisted Loan Processing and Risk Verification System",
        lifespan=lifespan,
    )

    application.add_middleware(
        SessionMiddleware,
        secret_key=settings.secret_key,
        same_site="lax",
        https_only=settings.session_cookie_https_only,
    )

    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    application.include_router(auth.router)
    application.include_router(customer.router)
    application.include_router(officer.router)
    application.include_router(admin.router)
    application.include_router(risk_api.router)

    return application


app = create_app()
