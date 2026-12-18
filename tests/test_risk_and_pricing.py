"""Comprehensive tests for Feature 2: ML Credit Risk, SHAP, Anomalies, Pricing & What-If Simulator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from sqlalchemy import select

from app.models import Application, AuditLog
from app.services.risk_engine import (
    assign_risk_band,
    calculate_monthly_emi,
    clear_predictor_cache,
    compute_rate_breakdown,
    compute_tenure_adjustment,
    generate_amortization_schedule,
    get_risk_predictor,
)
from app.services.risk_engine.anomalies import detect_application_anomalies
from app.services.risk_engine.features import application_to_frame, engineer_features
from app.services.risk_engine.train_risk_model import train
from tests.conftest import extract_csrf, login_as


def _low_risk_applicant() -> dict:
    return {
        "loan_purpose": "Home",
        "amount_requested": 400_000.0,
        "tenure_months": 36,
        "monthly_income": 120_000.0,
        "employment_type": "Government",
        "years_employed": 12.0,
        "age": 38,
    }


def _high_risk_applicant() -> dict:
    return {
        "loan_purpose": "Business",
        "amount_requested": 1_800_000.0,
        "tenure_months": 24,
        "monthly_income": 25_000.0,
        "employment_type": "Other",
        "years_employed": 0.3,
        "age": 22,
    }


def test_training_pipeline_serialization_and_singleton_inference(tmp_path: Path):
    """Training script compares LR & RF, saves calibrated bundle + metrics.json, and caches loader."""
    artifact_dir = tmp_path / "risk_artifacts"
    result = train(output_dir=artifact_dir, n_rows=1500, seed=7, fast=True)

    assert (artifact_dir / "risk_model.joblib").is_file()
    assert (artifact_dir / "metadata.json").is_file()
    assert (artifact_dir / "metrics.json").is_file()

    metrics = json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["selected_model"] in ("logistic_regression", "random_forest")
    for model_name in ("logistic_regression", "random_forest"):
        m = metrics["models"][model_name]
        assert 0.70 <= m["roc_auc"] <= 1.0
        assert 0.0 <= m["brier_score"] <= 0.25
        assert set(m["confusion_matrix"].keys()) == {"tn", "fp", "fn", "tp"}

    clear_predictor_cache()
    p1 = get_risk_predictor(artifact_dir)
    p2 = get_risk_predictor(artifact_dir)
    assert p1 is p2  # Singleton cache: never reloads from disk per request

    low_out = p1.predict(_low_risk_applicant())
    high_out = p1.predict(_high_risk_applicant())

    for out in (low_out, high_out):
        assert 0.0 <= out["probability_of_default"] <= 1.0
        assert 0.0 <= out["risk_score_100"] <= 100.0
        assert out["risk_band"] in ("low", "medium", "high", "very_high")
        assert out["advisory"]["final_authority"] == "officer"

    assert low_out["probability_of_default"] < high_out["probability_of_default"]
    assert result["metadata"]["training_rows"] == 1500


@pytest.mark.parametrize(
    ("pd_val", "expected_band", "expected_premium", "expected_scrutiny"),
    [
        (0.000, "low", 0.50, False),
        (0.149, "low", 0.50, False),
        (0.150, "medium", 2.25, False),
        (0.299, "medium", 2.25, False),
        (0.300, "high", 4.75, False),
        (0.499, "high", 4.75, False),
        (0.500, "very_high", 7.50, True),
        (0.950, "very_high", 7.50, True),
    ],
)
def test_risk_band_boundary_conditions_and_rate_formula(
    pd_val: float,
    expected_band: str,
    expected_premium: float,
    expected_scrutiny: bool,
):
    """Risk band boundaries (0.149, 0.15, 0.30, 0.50) and Final Rate = Base + Premium + Tenure."""
    rule = assign_risk_band(pd_val)
    assert rule.key == expected_band
    assert rule.risk_premium == pytest.approx(expected_premium)

    # Check all three tenure brackets: <=24 (+0.00), 25..60 (+0.50), >60 (+1.00)
    bd_short = compute_rate_breakdown(pd_val, 24, base_rate=8.50)
    assert bd_short["tenure_adjustment"] == 0.00
    assert bd_short["final_annual_rate"] == pytest.approx(8.50 + expected_premium + 0.00)
    assert bd_short["requires_scrutiny"] is expected_scrutiny

    bd_mid = compute_rate_breakdown(pd_val, 48, base_rate=8.50)
    assert bd_mid["tenure_adjustment"] == 0.50
    assert bd_mid["final_annual_rate"] == pytest.approx(8.50 + expected_premium + 0.50)

    bd_long = compute_rate_breakdown(pd_val, 84, base_rate=8.50)
    assert bd_long["tenure_adjustment"] == 1.00
    assert bd_long["final_annual_rate"] == pytest.approx(8.50 + expected_premium + 1.00)


def test_pricing_validation_errors():
    """Out-of-range PD or invalid tenure raises ValueError."""
    for bad_pd in (-0.01, 1.001, math.nan, math.inf):
        with pytest.raises(ValueError):
            assign_risk_band(bad_pd)
    with pytest.raises(ValueError):
        compute_tenure_adjustment(0)
    with pytest.raises(ValueError):
        compute_tenure_adjustment(-12)


def test_exact_emi_math_zero_drift_and_prepayments():
    """Verify exact reducing-balance EMI against reference values, r=0, and prepayment savings."""
    assert calculate_monthly_emi(100_000, 12.0, 12) == pytest.approx(8884.88, abs=0.01)
    assert calculate_monthly_emi(500_000, 9.0, 24) == pytest.approx(22842.37, abs=0.01)
    assert calculate_monthly_emi(1_500_000, 9.5, 60) == pytest.approx(31502.79, abs=0.01)
    assert calculate_monthly_emi(120_000, 0.0, 12) == 10_000.0

    # Drift-free closing balance == 0.00 across awkward principals and tenures
    for principal, rate, tenure in [
        (333_333.33, 9.25, 36),
        (789_123.0, 13.75, 84),
        (250_000.0, 0.0, 24),
    ]:
        amort = generate_amortization_schedule(principal, rate, tenure)
        assert len(amort["schedule"]) == tenure
        assert amort["schedule"][-1]["closing_balance"] == 0.0
        assert amort["total_interest"] == pytest.approx(
            amort["total_payment"] - amort["principal"], abs=0.02
        )

    # Prepayment reduces total interest & shortens effective tenure while closing at 0.00
    base_amort = generate_amortization_schedule(600_000, 10.75, 48)
    prepay_amort = generate_amortization_schedule(
        600_000, 10.75, 48, monthly_prepayment=4_000.0, lump_sum_prepayment=25_000.0, lump_sum_month=3
    )
    assert prepay_amort["total_interest"] < base_amort["total_interest"]
    assert prepay_amort["interest_saved"] > 0.0
    assert prepay_amort["effective_tenure_months"] < 48
    assert prepay_amort["schedule"][-1]["closing_balance"] == 0.0

    with pytest.raises(ValueError):
        generate_amortization_schedule(-10_000, 9.0, 12)
    with pytest.raises(ValueError):
        generate_amortization_schedule(100_000, 9.0, 12, monthly_prepayment=-50.0)


def test_shap_drivers_and_anomaly_detection_human_readable():
    """Predictor generates human-readable SHAP drivers and flags anomalous applications."""
    predictor = get_risk_predictor()
    res = predictor.predict(_high_risk_applicant())

    drivers = res["shap_drivers"]
    assert 3 <= len(drivers) <= 5
    for d in drivers:
        assert isinstance(d["summary"], str) and "% risk)" in d["summary"]
        assert d["direction"] in ("increases_risk", "reduces_risk")
        assert isinstance(d["shap_value"], float)

    # Verify anomaly rules catch career-vs-age mismatch, excessive EMI burden, and retirement maturity
    anomalous_raw = {
        "loan_purpose": "Personal",
        "amount_requested": 2_000_000.0,
        "tenure_months": 84,
        "monthly_income": 30_000.0,
        "employment_type": "Salaried",
        "years_employed": 15.0,
        "age": 24,
    }
    eng = engineer_features(application_to_frame(anomalous_raw))
    flags = detect_application_anomalies(anomalous_raw, eng)
    codes = {f["code"] for f in flags}
    assert "career_age_mismatch" in codes
    assert "excessive_emi_burden" in codes
    assert "high_loan_to_income" in codes
    assert all(len(f["reason"]) > 20 for f in flags)


def test_end_to_end_api_assess_rate_breakdown_simulate_and_rejection_report(
    client, seed_users, db_session_factory
):
    """End-to-end API & UI test for submission, rate breakdown, What-If simulator, assess, and rejection report."""
    # Unauthenticated API requests return 401
    assert client.get("/api/applications/1/rate-breakdown").status_code == 401
    assert (
        client.post("/api/emi/simulate", json={"amount": 100_000, "tenure_months": 12}).status_code
        == 401
    )

    # 1. Alice submits a loan application -> auto-scored with Feature 2 dynamic rate
    login_as(client, "alice@credverify.test", "Customer@123")
    apply_page = client.get("/apply")
    csrf = extract_csrf(apply_page.text)
    sub_resp = client.post(
        "/apply",
        data={
            "loan_purpose": "Personal",
            "amount_requested": "450000",
            "tenure_months": "24",
            "monthly_income": "32000",
            "employment_type": "Self-Employed",
            "years_employed": "1.0",
            "age": "25",
            "csrf_token": csrf,
        },
        files={
            "salary_slip": ("salary.pdf", b"%PDF-1.4 salary", "application/pdf"),
            "id_proof": ("id.png", b"\x89PNG\r\n\x1a\nid", "image/png"),
        },
        follow_redirects=False,
    )
    assert sub_resp.status_code == 303
    app_id = int(sub_resp.headers["location"].split("/")[-1])

    # 2. Rate breakdown API returns full personalized pricing, schedule, SHAP drivers & anomalies
    bd_resp = client.get(f"/api/applications/{app_id}/rate-breakdown")
    assert bd_resp.status_code == 200
    bd_json = bd_resp.json()
    assert bd_json["application_id"] == app_id
    assert 0.0 <= bd_json["probability_of_default"] <= 1.0
    assert bd_json["rate_breakdown"]["is_dynamic"] is True
    assert bd_json["amortization_schedule"][-1]["closing_balance"] == 0.0
    assert len(bd_json["shap_drivers"]) >= 3

    original_rate = bd_json["rate_breakdown"]["final_annual_rate"]
    original_emi = bd_json["emi_summary"]["monthly_emi"]

    # 3. What-If EMI Simulator tests different tenure (48m -> +0.50% tenure adj) & prepayment without mutating DB
    sim_resp = client.post(
        "/api/emi/simulate",
        json={
            "application_id": app_id,
            "amount": 300_000,
            "tenure_months": 48,
            "monthly_prepayment": 2_000,
        },
    )
    assert sim_resp.status_code == 200
    sim_json = sim_resp.json()
    assert sim_json["rate_breakdown"]["tenure_adjustment"] == 0.50
    assert sim_json["annual_rate"] == pytest.approx(original_rate + 0.50)
    assert sim_json["interest_saved"] > 0
    assert sim_json["schedule"][-1]["closing_balance"] == 0.0

    with db_session_factory() as db:
        row = db.get(Application, app_id)
        assert row.amount_requested == 450_000.0
        assert row.tenure_months == 24
        assert row.final_interest_rate == pytest.approx(original_rate)
        assert row.monthly_emi == pytest.approx(original_emi)

    # Customer cannot trigger officer-only /api/risk/assess/{id}
    assert client.post(f"/api/risk/assess/{app_id}").status_code == 403

    # 4. Bob cannot read Alice's rate breakdown or simulate against Alice's application
    client.get("/logout")
    login_as(client, "bob@credverify.test", "Customer@123")
    assert client.get(f"/api/applications/{app_id}/rate-breakdown").status_code == 403
    assert (
        client.post(
            "/api/emi/simulate",
            json={"application_id": app_id, "amount": 200_000, "tenure_months": 24},
        ).status_code
        == 403
    )

    # 5. Officer re-assesses via API, views SHAP/Anomaly dashboard, and rejects -> Alice sees Explainable Reason Report
    client.get("/logout")
    login_as(client, "officer@credverify.test", "Officer@123")

    assess_resp = client.post(f"/api/risk/assess/{app_id}")
    assert assess_resp.status_code == 200
    assess_json = assess_resp.json()
    assert assess_json["application_id"] == app_id
    assert 0.0 <= assess_json["risk_score_100"] <= 100.0

    off_detail = client.get(f"/officer/applications/{app_id}")
    assert off_detail.status_code == 200
    assert "Top SHAP Risk Drivers" in off_detail.text
    assert "AI Risk Score (out of 100)" in off_detail.text
    off_csrf = extract_csrf(off_detail.text)

    assert (
        client.post(
            f"/officer/applications/{app_id}/review",
            data={"csrf_token": off_csrf},
            follow_redirects=False,
        ).status_code
        == 303
    )
    off_detail2 = client.get(f"/officer/applications/{app_id}")
    off_csrf2 = extract_csrf(off_detail2.text)
    assert (
        client.post(
            f"/officer/applications/{app_id}/decision",
            data={
                "decision": "rejected",
                "reason": "High EMI-to-income burden and short self-employment track record.",
                "csrf_token": off_csrf2,
            },
            follow_redirects=False,
        ).status_code
        == 303
    )

    with db_session_factory() as db:
        actions = set(
            db.scalars(select(AuditLog.action).where(AuditLog.application_id == app_id)).all()
        )
        assert "risk_assessed" in actions

    # Customer sees Explainable Decision & Credit Risk Reason Report with SHAP factors
    client.get("/logout")
    login_as(client, "alice@credverify.test", "Customer@123")
    cust_detail = client.get(f"/applications/{app_id}")
    assert cust_detail.status_code == 200
    assert "Explainable Decision" in cust_detail.text
    assert "Interactive What-If EMI" in cust_detail.text
    assert "% risk)" in cust_detail.text
