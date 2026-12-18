"""Password hashing, CSRF tokens, session helpers, and role dependencies."""

import secrets
from typing import Optional
from fastapi import Depends, HTTPException, Request, status
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

SESSION_USER_ID_KEY = "user_id"
SESSION_CSRF_KEY = "csrf_token"


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    return pwd_context.verify(plain_password, password_hash)


def get_or_create_csrf_token(request: Request) -> str:
    """Return the per-session CSRF token, creating one if absent."""
    token = request.session.get(SESSION_CSRF_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        request.session[SESSION_CSRF_KEY] = token
    return token


def verify_csrf_token(request: Request, submitted_token: Optional[str]) -> bool:
    """Validate submitted CSRF token against the session token in constant time."""
    expected = request.session.get(SESSION_CSRF_KEY)
    if not expected or not submitted_token:
        return False
    return secrets.compare_digest(str(expected), str(submitted_token))


def require_csrf(request: Request, submitted_token: Optional[str]) -> None:
    """Raise HTTP 403 if the CSRF token is missing or invalid."""
    if not verify_csrf_token(request, submitted_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing CSRF token. Please refresh the page and try again.",
        )


def login_user_session(request: Request, user: User) -> None:
    """Persist authenticated user identity in the signed session cookie."""
    request.session[SESSION_USER_ID_KEY] = user.id
    # Rotate CSRF token on login to prevent session fixation
    request.session[SESSION_CSRF_KEY] = secrets.token_urlsafe(32)


def logout_user_session(request: Request) -> None:
    """Clear user identity from the session cookie."""
    request.session.clear()


def get_current_user_optional(
    request: Request, db: Session = Depends(get_db)
) -> Optional[User]:
    """Return the currently logged-in User or None if unauthenticated."""
    user_id = request.session.get(SESSION_USER_ID_KEY)
    if not user_id:
        return None
    user = db.get(User, user_id)
    if user is None:
        request.session.pop(SESSION_USER_ID_KEY, None)
    return user


def require_authenticated_user(
    user: Optional[User] = Depends(get_current_user_optional),
) -> User:
    """Require an authenticated user; redirect browsers to /login when unauthenticated."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": "/login"},
        )
    return user


def require_customer(user: User = Depends(require_authenticated_user)) -> User:
    """Allow access only to users with role 'customer'."""
    if user.role != "customer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Customer access required.",
        )
    return user


def require_officer(user: User = Depends(require_authenticated_user)) -> User:
    """Allow access only to users with role 'officer'."""
    if user.role != "officer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Officer access required.",
        )
    return user


def require_admin(user: User = Depends(require_authenticated_user)) -> User:
    """Allow access only to users with role 'admin'."""
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required.",
        )
    return user
