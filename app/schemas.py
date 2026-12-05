"""Pydantic v2 validation schemas for forms and domain inputs."""

import re
from typing import Literal
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

LOAN_PURPOSES = ("Home", "Education", "Vehicle", "Personal", "Business")
TENURE_OPTIONS = (12, 24, 36, 48, 60, 84)
EMPLOYMENT_TYPES = ("Salaried", "Self-Employed", "Business Owner", "Government", "Other")


def format_validation_errors(exc: ValidationError) -> dict[str, str]:
    """Convert a Pydantic ValidationError into a field -> message dictionary."""
    errors: dict[str, str] = {}
    for err in exc.errors():
        loc = err.get("loc") or ()
        field = str(loc[0]) if loc else "__all__"
        msg = err.get("msg", "Invalid value.")
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        errors.setdefault(field, msg)
    return errors


class RegisterSchema(BaseModel):
    """Validation schema for public customer registration."""

    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=1, max_length=128)

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        return cleaned

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not EMAIL_PATTERN.match(cleaned):
            raise ValueError("Enter a valid email address.")
        return cleaned

    @model_validator(mode="after")
    def passwords_match(self) -> "RegisterSchema":
        if self.password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


class LoginSchema(BaseModel):
    """Validation schema for user login."""

    email: str
    password: str = Field(..., min_length=1)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not EMAIL_PATTERN.match(cleaned):
            raise ValueError("Enter a valid email address.")
        return cleaned


class LoanApplicationSchema(BaseModel):
    """Validation schema for loan application submission."""

    loan_purpose: Literal["Home", "Education", "Vehicle", "Personal", "Business"]
    amount_requested: float = Field(..., gt=0, le=100_000_000)
    tenure_months: int
    monthly_income: float = Field(..., gt=0, le=50_000_000)
    employment_type: Literal["Salaried", "Self-Employed", "Business Owner", "Government", "Other"]
    years_employed: float = Field(..., ge=0, le=60)
    age: int = Field(..., ge=18, le=75)

    @field_validator("tenure_months")
    @classmethod
    def validate_tenure(cls, value: int) -> int:
        if value not in TENURE_OPTIONS:
            raise ValueError("Tenure must be one of 12, 24, 36, 48, 60, or 84 months.")
        return value


class EMICalculatorSchema(BaseModel):
    """Validation schema for standalone EMI calculator."""

    amount: float = Field(..., gt=0, le=1_000_000_000)
    annual_rate: float = Field(..., ge=0, le=100)
    tenure_months: int = Field(..., gt=0, le=480)


class DecisionSchema(BaseModel):
    """Validation schema for officer approve/reject decision."""

    decision: Literal["approved", "rejected"]
    reason: str = Field(..., max_length=2000)

    @field_validator("reason")
    @classmethod
    def require_non_empty_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("A decision reason is mandatory.")
        return cleaned
