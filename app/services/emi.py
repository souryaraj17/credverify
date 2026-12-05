"""Pure EMI calculation and monthly amortization schedule builder."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EMIScheduleRow:
    """Single month in a loan amortization schedule."""

    month_no: int
    opening_balance: float
    emi: float
    interest_part: float
    principal_part: float
    closing_balance: float


@dataclass(frozen=True)
class EMISummary:
    """Calculated EMI summary and complete month-by-month repayment schedule."""

    principal: float
    annual_rate: float
    tenure_months: int
    emi: float
    total_interest: float
    total_payment: float
    schedule: list[EMIScheduleRow]


def validate_emi_inputs(amount: float, annual_rate: float, tenure_months: int) -> None:
    """Validate loan amount, annual interest rate, and tenure."""
    if amount <= 0:
        raise ValueError("Loan amount must be greater than 0.")
    if tenure_months <= 0:
        raise ValueError("Tenure in months must be greater than 0.")
    if annual_rate < 0:
        raise ValueError("Annual interest rate cannot be negative.")


def calculate_emi(amount: float, annual_rate: float, tenure_months: int) -> float:
    """Compute monthly EMI rounded to 2 decimal places."""
    validate_emi_inputs(amount, annual_rate, tenure_months)
    if annual_rate == 0:
        return round(amount / tenure_months, 2)

    monthly_rate = annual_rate / 12.0 / 100.0
    factor = (1.0 + monthly_rate) ** tenure_months
    raw_emi = amount * monthly_rate * factor / (factor - 1.0)
    return round(raw_emi, 2)


def build_emi_schedule(
    amount: float, annual_rate: float, tenure_months: int
) -> EMISummary:
    """Compute monthly EMI, totals, and exact amortization schedule."""
    validate_emi_inputs(amount, annual_rate, tenure_months)
    monthly_emi = calculate_emi(amount, annual_rate, tenure_months)
    monthly_rate = annual_rate / 12.0 / 100.0

    schedule: list[EMIScheduleRow] = []
    opening = round(amount, 2)
    total_interest = 0.0
    total_payment = 0.0

    for month_no in range(1, tenure_months + 1):
        interest_part = round(opening * monthly_rate, 2) if monthly_rate > 0 else 0.0

        if month_no == tenure_months:
            # Clear any accumulated rounding drift on the final installment
            principal_part = round(opening, 2)
            installment = round(principal_part + interest_part, 2)
            closing = 0.0
        else:
            principal_part = round(monthly_emi - interest_part, 2)
            if principal_part > opening:
                principal_part = opening
            installment = round(principal_part + interest_part, 2)
            closing = round(opening - principal_part, 2)

        schedule.append(
            EMIScheduleRow(
                month_no=month_no,
                opening_balance=opening,
                emi=installment,
                interest_part=interest_part,
                principal_part=principal_part,
                closing_balance=closing,
            )
        )
        total_interest = round(total_interest + interest_part, 2)
        total_payment = round(total_payment + installment, 2)
        opening = closing

    return EMISummary(
        principal=round(amount, 2),
        annual_rate=round(annual_rate, 4),
        tenure_months=tenure_months,
        emi=monthly_emi,
        total_interest=total_interest,
        total_payment=total_payment,
        schedule=schedule,
    )
