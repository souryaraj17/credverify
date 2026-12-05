"""Jinja2 template environment, flash message helpers, and context injection."""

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
        "csrf_token": get_or_create_csrf_token(request),
        "flashes": pop_flashes(request),
        "default_annual_rate": settings.default_annual_rate,
    }
    if context:
        ctx.update(context)
    return templates.TemplateResponse(request, template_name, ctx, status_code=status_code)
