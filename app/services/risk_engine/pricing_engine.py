"""Risk banding and dynamic interest rate calculation engine (Feature 2).

Maps a calibrated Probability of Default (PD in [0.0, 1.0]) and loan tenure
to an explainable interest rate breakdown:

    Final Annual Rate = Base Rate + Risk Premium + Tenure Adjustment
"""

from __future__ import annotations

import math
from typing import Any, Optional

from app.services.risk_engine import config


def validate_pd(probability_of_default: float) -> float:
    """Ensure probability_of_default is a finite float within [0.0, 1.0]."""
    if probability_of_default is None or isinstance(probability_of_default, bool):
        raise ValueError("probability_of_default must be a float between 0.0 and 1.0.")
    pd_val = float(probability_of_default)
    if math.isnan(pd_val) or math.isinf(pd_val) or pd_val < 0.0 or pd_val > 1.0:
        raise ValueError(
            f"probability_of_default must be between 0.0 and 1.0, got {probability_of_default!r}."
        )
    return pd_val


def assign_risk_band(probability_of_default: float) -> config.RiskBandRule:
    """Map PD to a RiskBandRule using configured upper-exclusive thresholds.

    Default thresholds:
      - Low Risk:       PD < 0.15          -> +0.50%
      - Medium Risk:    0.15 <= PD < 0.30  -> +2.25%
      - High Risk:      0.30 <= PD < 0.50  -> +4.75%
      - Very High Risk: PD >= 0.50         -> +7.50%
    """
    pd_val = validate_pd(probability_of_default)
    for rule in config.RISK_BANDS:
        if pd_val < rule.pd_upper_exclusive:
            return rule
    return config.RISK_BANDS[-1]


def compute_tenure_adjustment(tenure_months: int) -> float:
    """Return annual % adjustment for the requested repayment tenure in months."""
    if isinstance(tenure_months, bool) or int(tenure_months) <= 0:
        raise ValueError("tenure_months must be a positive integer.")
    months = int(tenure_months)
    for max_months, adjustment in config.TENURE_ADJUSTMENTS:
        if months <= max_months:
            return round(float(adjustment), 2)
    return round(float(config.TENURE_ADJUSTMENTS[-1][1]), 2)


def compute_rate_breakdown(
    probability_of_default: float,
    tenure_months: int,
    *,
    base_rate: Optional[float] = None,
) -> dict[str, Any]:
    """Compute the full transparent dynamic interest rate breakdown."""
    pd_val = validate_pd(probability_of_default)
    band = assign_risk_band(pd_val)
    tenure_adj = compute_tenure_adjustment(tenure_months)

    effective_base = round(float(config.BASE_RATE if base_rate is None else base_rate), 2)
    risk_premium = round(float(band.risk_premium), 2)
    final_annual_rate = round(effective_base + risk_premium + tenure_adj, 2)
    requires_scrutiny = band.key in config.SCRUTINY_BANDS

    return {
        "base_rate": effective_base,
        "risk_band": band.key,
        "risk_band_label": f"{band.label} Risk",
        "risk_premium": risk_premium,
        "tenure_adjustment": tenure_adj,
        "final_annual_rate": final_annual_rate,
        "final_rate": final_annual_rate,
        "probability_of_default": round(pd_val, 6),
        "risk_score_100": round(pd_val * 100.0, 1),
        "requires_scrutiny": requires_scrutiny,
        "is_dynamic": True,
    }
