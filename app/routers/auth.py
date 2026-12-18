"""Public landing page and authentication routes (register, login, logout)."""

from typing import Optional
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.schemas import LoginSchema, RegisterSchema, format_validation_errors
from app.security import (
    get_current_user_optional,
    hash_password,
    login_user_session,
    logout_user_session,
    require_csrf,
    verify_password,
)
from app.services.audit import write_audit
from app.templating import flash, render_template

router = APIRouter(tags=["auth"])


def _home_redirect_for(user: User) -> str:
    """Return the role-appropriate home route after login."""
    if user.role == "admin":
        return "/admin/integrity"
    if user.role == "officer":
        return "/officer/applications"
    return "/dashboard"


@router.get("/")
def landing_page(
    request: Request,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Render public CredVerify landing page."""
    return render_template(request, "landing.html", current_user=current_user)


@router.get("/register")
def register_page(
    request: Request,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Render customer registration form."""
    if current_user is not None:
        return RedirectResponse(url=_home_redirect_for(current_user), status_code=303)
    return render_template(
        request,
        "register.html",
        context={"form_data": {}, "errors": {}},
    )


@router.post("/register")
def register_submit(
    request: Request,
    full_name: str = Form(""),
    email: str = Form(""),
    password: str = Form(""),
    confirm_password: str = Form(""),
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
):
    """Create a new customer account (role is always forced to 'customer')."""
    require_csrf(request, csrf_token)
    form_data = {"full_name": full_name, "email": email}

    try:
        validated = RegisterSchema(
            full_name=full_name,
            email=email,
            password=password,
            confirm_password=confirm_password,
        )
    except ValidationError as exc:
        errors = format_validation_errors(exc)
        if "__all__" in errors and "confirm_password" not in errors:
            errors["confirm_password"] = errors.pop("__all__")
        return render_template(
            request,
            "register.html",
            context={"form_data": form_data, "errors": errors},
            status_code=400,
        )

    existing = db.scalar(select(User).where(User.email == validated.email))
    if existing is not None:
        return render_template(
            request,
            "register.html",
            context={
                "form_data": form_data,
                "errors": {"email": "An account with this email already exists."},
            },
            status_code=400,
        )

    user = User(
        full_name=validated.full_name,
        email=validated.email,
        password_hash=hash_password(validated.password),
        role="customer",
    )
    db.add(user)
    db.flush()
    write_audit(
        db,
        action="register",
        user_id=user.id,
        new_value=f"role=customer;email={user.email}",
    )
    db.commit()

    flash(request, "Registration successful. Please log in with your credentials.", "success")
    return RedirectResponse(url="/login", status_code=303)


@router.get("/login")
def login_page(
    request: Request,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Render login form."""
    if current_user is not None:
        return RedirectResponse(url=_home_redirect_for(current_user), status_code=303)
    return render_template(
        request,
        "login.html",
        context={"form_data": {}, "errors": {}},
    )


@router.post("/login")
def login_submit(
    request: Request,
    email: str = Form(""),
    password: str = Form(""),
    csrf_token: str = Form(""),
    db: Session = Depends(get_db),
):
    """Authenticate user credentials and initialize signed cookie session."""
    require_csrf(request, csrf_token)
    form_data = {"email": email}

    try:
        validated = LoginSchema(email=email, password=password)
    except ValidationError as exc:
        return render_template(
            request,
            "login.html",
            context={"form_data": form_data, "errors": format_validation_errors(exc)},
            status_code=400,
        )

    user = db.scalar(select(User).where(User.email == validated.email))
    if user is None or not verify_password(validated.password, user.password_hash):
        return render_template(
            request,
            "login.html",
            context={
                "form_data": form_data,
                "errors": {"__all__": "Invalid email or password."},
            },
            status_code=401,
        )

    login_user_session(request, user)
    write_audit(
        db,
        action="login",
        user_id=user.id,
        new_value=f"role={user.role}",
    )
    db.commit()

    flash(request, f"Welcome back, {user.full_name}.", "success")
    return RedirectResponse(url=_home_redirect_for(user), status_code=303)


@router.get("/logout")
def logout(
    request: Request,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Clear session cookie and record logout audit event."""
    if current_user is not None:
        write_audit(
            db,
            action="logout",
            user_id=current_user.id,
            new_value=f"role={current_user.role}",
        )
        db.commit()
    logout_user_session(request)
    flash(request, "You have been logged out.", "info")
    return RedirectResponse(url="/", status_code=303)
