"""Unit tests for pure EMI calculation and amortization schedule logic."""

import pytest

from app.services.emi import build_emi_schedule, calculate_emi


def test_known_emi_value():
    """100,000 at 12% annual rate for 12 months gives EMI ~ 8884.88."""
    emi = calculate_emi(100000, 12.0, 12)
    assert emi == pytest.approx(8884.88, abs=0.01)


def test_zero_interest_rate_case():
    """Zero annual interest rate divides principal evenly across months."""
    summary = build_emi_schedule(120000, 0.0, 12)
    assert summary.emi == 10000.0
    assert summary.total_interest == 0.0
    assert summary.total_payment == 120000.0
    assert len(summary.schedule) == 12
    assert summary.schedule[-1].closing_balance == 0.0


def test_schedule_length_and_final_balance_zero():
    """Schedule length equals tenure and final month closes balance at exactly 0."""
    for tenure in (12, 24, 36, 48, 60, 84):
        summary = build_emi_schedule(543210.0, 11.0, tenure)
        assert len(summary.schedule) == tenure
        assert summary.schedule[0].month_no == 1
        assert summary.schedule[-1].month_no == tenure
        assert summary.schedule[-1].closing_balance == 0.0


def test_invalid_emi_inputs_rejected():
    """Negative or zero amount/tenure and negative rate raise ValueError."""
    with pytest.raises(ValueError):
        build_emi_schedule(0, 11.0, 12)
    with pytest.raises(ValueError):
        build_emi_schedule(100000, 11.0, 0)
    with pytest.raises(ValueError):
        build_emi_schedule(100000, -1.0, 12)
