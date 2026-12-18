"""Jinja2 template environment, Indian currency filter, UI config, and flash helpers."""

from pathlib import Path
from typing import Any, Optional
from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.models import User
from app.security import get_or_create_csrf_token

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

FLASH_SESSION_KEY = "_flashes"

UI_CONFIG: dict[str, Any] = {
    "status_labels": {
        "submitted": "Submitted",
        "under_review": "Under Review",
        "approved": "Approved",
        "rejected": "Rejected",
    },
    "sla_labels": {
        "breached": "Breached",
        "escalated": "Escalated",
        "at_risk": "At Risk",
        "on_track": "On Track",
        "completed": "Completed",
    },
    "sla_thresholds": {
        "at_risk_hours": int(settings.sla_warning_hours),
        "escalated_hours": int(settings.sla_escalation_hours),
        "default_days": int(round(settings.sla_default_hours / 24.0)),
    },
    "risk_band_labels": {
        "low": "Low Risk",
        "medium": "Medium Risk",
        "high": "High Risk",
        "very_high": "Very High Risk",
    },
    "role_labels": {
        "customer": "Applicant",
        "officer": "Loan Officer",
        "admin": "System Administrator",
    },
}


def format_inr(value: Any, decimals: int = 2) -> str:
    """Format a number in Indian Rupee lakh/crore grouping (e.g., ₹12,50,000.00)."""
    if value is None or value == "":
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)

    negative = num < 0
    num = abs(num)
    fixed = f"{num:.{decimals}f}"
    if "." in fixed:
        int_part, frac_part = fixed.split(".", 1)
    else:
        int_part, frac_part = fixed, ""

    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        grouped = ",".join(groups) + "," + last3
    else:
        grouped = int_part

    sign = "-" if negative else ""
    if decimals > 0:
        return f"{sign}\u20b9{grouped}.{frac_part}"
    return f"{sign}\u20b9{grouped}"


templates.env.filters["inr"] = format_inr


def flash(request: Request, message: str, category: str = "info") -> None:
    """Queue a one-time flash message in the user's session."""
    flashes: list[dict[str, str]] = list(request.session.get(FLASH_SESSION_KEY, []))
    flashes.append({"category": category, "message": message})
    request.session[FLASH_SESSION_KEY] = flashes


def pop_flashes(request: Request) -> list[dict[str, str]]:
    """Retrieve and clear queued flash messages from the session."""
    return list(request.session.pop(FLASH_SESSION_KEY, []))


def render_template(
    request: Request,
    template_name: str,
    context: Optional[dict[str, Any]] = None,
    current_user: Optional[User] = None,
    status_code: int = 200,
) -> HTMLResponse:
    """Render a Jinja2 template with standard global context and flash messages."""
    ctx: dict[str, Any] = {
        "app_name": settings.app_name,
        "current_user": current_user,
        "current_path": request.url.path,
        "csrf_token": get_or_create_csrf_token(request),
        "flashes": pop_flashes(request),
        "default_annual_rate": settings.default_annual_rate,
        "max_upload_mb": settings.max_upload_mb,
        "ui": UI_CONFIG,
    }
    if context:
        ctx.update(context)
    return templates.TemplateResponse(request, template_name, ctx, status_code=status_code)
