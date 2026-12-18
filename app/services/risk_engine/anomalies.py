"""Application anomaly detection and officer advisory verdict generator.

Detects domain-rule and statistical (IsolationForest) anomalies across the 7
collected applicant fields and produces clear human-readable explanations.
The output is strictly advisory: final approval or rejection always remains
with the loan officer.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import pandas as pd

from app.services.risk_engine import config
from app.services.risk_engine.features import NUMERIC_FEATURES


def detect_application_anomalies(
    raw_data: Mapping[str, Any],
    engineered_df: pd.DataFrame,
    *,
    anomaly_detector=None,
    income_percentiles: Optional[tuple[float, float]] = None,
) -> list[dict[str, str]]:
    """Inspect an application for financial, demographic, and statistical anomalies."""
    anomalies: list[dict[str, str]] = []

    amount = float(raw_data["amount_requested"])
    tenure = int(raw_data["tenure_months"])
    income = float(raw_data["monthly_income"])
    years_emp = float(raw_data["years_employed"])
    age = int(raw_data["age"])
    purpose = str(raw_data["loan_purpose"])
    emp_type = str(raw_data["employment_type"])

    eng = engineered_df.iloc[0]
    emi_to_income = float(eng["emi_to_income"])
    loan_to_income = float(eng["loan_to_income"])

    # 1. Career history vs age consistency
    max_possible_years = max(0.0, float(age - config.ANOMALY_MIN_WORKING_AGE))
    if years_emp > max_possible_years:
        implied_start = age - years_emp
        anomalies.append(
            {
                "code": "career_age_mismatch",
                "severity": "high",
                "title": "Employment duration inconsistent with age",
                "reason": (
                    f"Declared {years_emp:g} years of employment at age {age} "
                    f"(implies starting full-time work at age {implied_start:.1f}); "
                    "verify experience letters and ID proof."
                ),
            }
        )

    # 2. Excessive monthly EMI burden relative to income
    if emi_to_income >= config.ANOMALY_EMI_TO_INCOME_HIGH:
        anomalies.append(
            {
                "code": "excessive_emi_burden",
                "severity": "high",
                "title": "Severe EMI-to-income burden",
                "reason": (
                    f"Estimated monthly installment consumes {emi_to_income * 100:.1f}% "
                    f"of declared monthly income (\u20b9{income:,.0f}), exceeding the "
                    f"{config.ANOMALY_EMI_TO_INCOME_HIGH * 100:.0f}% affordability ceiling."
                ),
            }
        )
    elif emi_to_income >= config.ANOMALY_EMI_TO_INCOME_MEDIUM:
        anomalies.append(
            {
                "code": "elevated_emi_burden",
                "severity": "medium",
                "title": "Elevated EMI-to-income ratio",
                "reason": (
                    f"Estimated monthly installment takes {emi_to_income * 100:.1f}% "
                    f"of declared monthly income (\u20b9{income:,.0f}), above the standard "
                    f"{config.ANOMALY_EMI_TO_INCOME_MEDIUM * 100:.0f}% prudence guideline."
                ),
            }
        )

    # 3. Loan-to-annual-income leverage limit by purpose
    lti_limit = config.ANOMALY_LTI_LIMITS.get(purpose, config.ANOMALY_LTI_LIMITS["default"])
    if loan_to_income > lti_limit:
        anomalies.append(
            {
                "code": "high_loan_to_income",
                "severity": "high" if loan_to_income > lti_limit * 1.5 else "medium",
                "title": f"Unusually high loan multiple for {purpose} loan",
                "reason": (
                    f"Requested amount (\u20b9{amount:,.0f}) equals {loan_to_income:.1f}\u00d7 "
                    f"annual income, exceeding the {lti_limit:.1f}\u00d7 guideline for {purpose} loans."
                ),
            }
        )

    # 4. Age at loan maturity
    maturity_age = age + (tenure / 12.0)
    if maturity_age > config.ANOMALY_MAX_AGE_AT_MATURITY:
        anomalies.append(
            {
                "code": "maturity_age_exceeded",
                "severity": "medium",
                "title": "Loan extends past standard retirement age",
                "reason": (
                    f"Applicant (age {age}) with a {tenure}-month tenure will reach age "
                    f"{maturity_age:.1f} at loan maturity (threshold: {config.ANOMALY_MAX_AGE_AT_MATURITY})."
                ),
            }
        )

    # 5. Short employment tenure combined with large exposure
    if (
        years_emp < config.ANOMALY_SHORT_EMPLOYMENT_YEARS
        and amount > income * config.ANOMALY_SHORT_EMPLOYMENT_INCOME_MULTIPLE
    ):
        anomalies.append(
            {
                "code": "short_employment_high_ticket",
                "severity": "medium",
                "title": "Short employment history for requested ticket size",
                "reason": (
                    f"Only {years_emp:g} years in current {emp_type.lower()} role while requesting "
                    f"\u20b9{amount:,.0f} (>{config.ANOMALY_SHORT_EMPLOYMENT_INCOME_MULTIPLE:.0f}\u00d7 monthly income)."
                ),
            }
        )

    # 6. Portfolio income distribution outlier
    if income_percentiles is not None:
        inc_lo, inc_hi = income_percentiles
        if income < inc_lo:
            anomalies.append(
                {
                    "code": "low_income_outlier",
                    "severity": "medium",
                    "title": "Declared income in bottom 0.5% of portfolio",
                    "reason": (
                        f"Monthly income (\u20b9{income:,.0f}) falls below the 0.5th percentile "
                        f"(\u20b9{inc_lo:,.0f}); confirm subsistence and secondary income support."
                    ),
                }
            )
        elif income > inc_hi:
            anomalies.append(
                {
                    "code": "high_income_outlier",
                    "severity": "low",
                    "title": "Unusually high declared income (>99.5th percentile)",
                    "reason": (
                        f"Declared monthly income (\u20b9{income:,.0f}) exceeds the 99.5th percentile "
                        f"(\u20b9{inc_hi:,.0f}); cross-verify salary slips and bank credits carefully."
                    ),
                }
            )

    # 7. Multivariate statistical outlier via trained IsolationForest
    if anomaly_detector is not None:
        try:
            pred = int(anomaly_detector.predict(engineered_df[NUMERIC_FEATURES])[0])
            raw_score = float(anomaly_detector.decision_function(engineered_df[NUMERIC_FEATURES])[0])
            if pred == -1:
                anomalies.append(
                    {
                        "code": "multivariate_profile_outlier",
                        "severity": "medium" if not anomalies else "low",
                        "title": "Atypical multi-feature applicant profile (Isolation Forest)",
                        "reason": (
                            f"Joint combination of income (\u20b9{income:,.0f}), loan amount "
                            f"(\u20b9{amount:,.0f}), tenure ({tenure}m), age ({age}), and experience "
                            f"({years_emp:g} yrs) lies in the 3% tail of historical applications "
                            f"(isolation score {raw_score:.3f})."
                        ),
                    }
                )
        except Exception:
            pass

    return anomalies


def build_officer_advisory(
    probability_of_default: float,
    risk_band: str,
    anomalies: list[dict[str, str]],
) -> dict[str, Any]:
    """Produce a 0-100 AI score and advisory recommendation leaving final decision to the officer."""
    risk_score_100 = round(float(probability_of_default) * 100.0, 1)
    credit_health_100 = round((1.0 - float(probability_of_default)) * 100.0, 1)
    high_sev = any(a.get("severity") == "high" for a in anomalies)

    if risk_band == "very_high" or probability_of_default >= 0.50 or (
        probability_of_default >= 0.35 and high_sev
    ):
        code = "decline"
        label = config.RECOMMENDATIONS["decline"]
        summary = (
            f"AI Risk Score is {risk_score_100:.1f}/100 ({risk_band.replace('_', ' ').title()} band) "
            f"with {len(anomalies)} anomaly flag(s). Strict officer scrutiny or rejection advised "
            "unless compensating collateral/guarantor is verified."
        )
    elif risk_band in ("medium", "high") or len(anomalies) > 0:
        code = "review"
        label = config.RECOMMENDATIONS["review"]
        summary = (
            f"AI Risk Score is {risk_score_100:.1f}/100 with {len(anomalies)} anomaly flag(s). "
            "Officer should verify supporting documents and anomaly reasons before deciding."
        )
    else:
        code = "approve"
        label = config.RECOMMENDATIONS["approve"]
        summary = (
            f"AI Risk Score is {risk_score_100:.1f}/100 (Low Risk) with no anomalies detected. "
            "Profile is consistent with low-default borrowers; subject to officer document check."
        )

    return {
        "risk_score_100": risk_score_100,
        "credit_health_100": credit_health_100,
        "recommendation_code": code,
        "recommendation_label": label,
        "summary": summary,
        "anomaly_count": len(anomalies),
        "has_high_severity_anomaly": high_sev,
        "final_authority": "officer",
    }
