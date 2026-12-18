"""Reducing-balance EMI, drift-free amortization schedule, and What-If prepayment simulator."""

from __future__ import annotations

from typing import Any

from app.services.emi import build_emi_schedule, calculate_emi, validate_emi_inputs


def calculate_monthly_emi(principal: float, annual_rate: float, tenure_months: int) -> float:
    """Compute exact reducing-balance monthly EMI rounded to 2 decimal places."""
    return calculate_emi(float(principal), float(annual_rate), int(tenure_months))


def generate_amortization_schedule(
    principal: float,
    annual_rate: float,
    tenure_months: int,
    *,
    monthly_prepayment: float = 0.0,
    lump_sum_prepayment: float = 0.0,
    lump_sum_month: int = 1,
) -> dict[str, Any]:
    """Build EMI summary and drift-free amortization schedule with optional prepayments.

    When no prepayments are supplied, delegates directly to `app.services.emi.build_emi_schedule`
    so the entire codebase shares a single amortization implementation.
    """
    p = float(principal)
    rate = float(annual_rate)
    n = int(tenure_months)
    validate_emi_inputs(p, rate, n)

    extra_monthly = float(monthly_prepayment or 0.0)
    lump_sum = float(lump_sum_prepayment or 0.0)
    lump_month = int(lump_sum_month or 1)
    if extra_monthly < 0 or lump_sum < 0:
        raise ValueError("Prepayment amounts cannot be negative.")
    if lump_month < 1 or lump_month > n:
        lump_month = max(1, min(n, lump_month))

    baseline = build_emi_schedule(p, rate, n)

    if extra_monthly == 0.0 and lump_sum == 0.0:
        rows = [
            {
                "month": row.month_no,
                "month_no": row.month_no,
                "opening_balance": row.opening_balance,
                "emi": row.emi,
                "principal_component": row.principal_part,
                "interest_component": row.interest_part,
                "prepayment": 0.0,
                "principal_part": row.principal_part,
                "interest_part": row.interest_part,
                "closing_balance": row.closing_balance,
            }
            for row in baseline.schedule
        ]
        return {
            "principal": baseline.principal,
            "annual_rate": baseline.annual_rate,
            "tenure_months": n,
            "effective_tenure_months": n,
            "monthly_emi": baseline.emi,
            "total_payment": baseline.total_payment,
            "total_interest": baseline.total_interest,
            "interest_saved": 0.0,
            "months_saved": 0,
            "schedule": rows,
        }

    # Prepayment simulation: keep contractual monthly_emi constant and apply extra principal reduction
    monthly_emi = baseline.emi
    monthly_rate = rate / 12.0 / 100.0
    opening = round(p, 2)
    total_interest = 0.0
    total_payment = 0.0
    rows: list[dict[str, Any]] = []

    for month_no in range(1, n + 1):
        if opening <= 0.0:
            break
        interest_part = round(opening * monthly_rate, 2) if monthly_rate > 0 else 0.0
        scheduled_Extra = extra_monthly + (lump_sum if month_no == lump_month else 0.0)

        if month_no == n or round(monthly_emi - interest_part + scheduled_Extra, 2) >= opening:
            # Final payoff month (either contractual maturity or early payoff)
            regular_principal = min(opening, max(0.0, round(monthly_emi - interest_part, 2)))
            prepay_applied = round(max(0.0, opening - regular_principal), 2)
            principal_total = round(regular_principal + prepay_applied, 2)
            installment = round(regular_principal + interest_part, 2)
            closing = 0.0
        else:
            regular_principal = round(monthly_emi - interest_part, 2)
            prepay_applied = round(min(scheduled_Extra, max(0.0, opening - regular_principal)), 2)
            principal_total = round(regular_principal + prepay_applied, 2)
            installment = round(regular_principal + interest_part, 2)
            closing = round(opening - principal_total, 2)

        cash_outflow = round(installment + prepay_applied, 2)
        rows.append(
            {
                "month": month_no,
                "month_no": month_no,
                "opening_balance": opening,
                "emi": installment,
                "principal_component": principal_total,
                "interest_component": interest_part,
                "prepayment": prepay_applied,
                "principal_part": principal_total,
                "interest_part": interest_part,
                "closing_balance": closing,
            }
        )
        total_interest = round(total_interest + interest_part, 2)
        total_payment = round(total_payment + cash_outflow, 2)
        opening = closing

    interest_saved = round(max(0.0, baseline.total_interest - total_interest), 2)
    return {
        "principal": round(p, 2),
        "annual_rate": round(rate, 4),
        "tenure_months": n,
        "effective_tenure_months": len(rows),
        "monthly_emi": monthly_emi,
        "total_payment": total_payment,
        "total_interest": total_interest,
        "interest_saved": interest_saved,
        "months_saved": max(0, n - len(rows)),
        "schedule": rows,
    }
