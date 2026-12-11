"""Idempotent seed script for CredVerify demo users and sample loan applications."""

from datetime import timedelta
from pathlib import Path
import sys

# Allow running directly via `python scripts/seed.py` as well as `python -m scripts.seed`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sqlalchemy import func, select  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import Base, SessionLocal, engine, ensure_schema_extensions  # noqa: E402
from app.models import Application, EMISchedule, User, utc_now  # noqa: E402
from app.security import hash_password  # noqa: E402
from app.services.audit import write_audit  # noqa: E402
from app.services.emi import build_emi_schedule  # noqa: E402
from app.services.extensions import (  # noqa: E402
    check_documents,
    compute_priority,
    get_interest_rate,
    score_risk,
)
from app.services.sla_queue import (  # noqa: E402
    ensure_application_sla_fields,
    rerank_pending_applications,
)


def _get_or_create_user(db, full_name: str, email: str, password: str, role: str) -> tuple[User, bool]:
    """Return existing user by email or create a new one."""
    existing = db.scalar(select(User).where(User.email == email))
    if existing is not None:
        return existing, False

    user = User(
        full_name=full_name,
        email=email,
        password_hash=hash_password(password),
        role=role,
    )
    db.add(user)
    db.flush()
    write_audit(db, action="register", user_id=user.id, new_value=f"role={role};email={email}")
    return user, True


def seed() -> None:
    """Create demo officer, customers, and sample applications safely without duplicates."""
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    ensure_schema_extensions(engine)
    now = utc_now()

    with SessionLocal() as db:
        officer, _ = _get_or_create_user(
            db, "Priya Sharma", "officer@credverify.test", "Officer@123", "officer"
        )
        cust1, _ = _get_or_create_user(
            db, "Ananya Rao", "ananya@credverify.test", "Customer@123", "customer"
        )
        cust2, _ = _get_or_create_user(
            db, "Rohan Verma", "rohan@credverify.test", "Customer@123", "customer"
        )
        cust3, _ = _get_or_create_user(
            db, "Meera Nair", "meera@credverify.test", "Customer@123", "customer"
        )

        existing_apps = db.scalar(select(func.count(Application.id))) or 0
        if existing_apps == 0:
            sample_specs = [
                {
                    "customer": cust1,
                    "loan_purpose": "Home",
                    "amount_requested": 1500000.0,
                    "tenure_months": 60,
                    "monthly_income": 95000.0,
                    "employment_type": "Salaried",
                    "years_employed": 6.0,
                    "age": 32,
                    "status": "approved",
                    "officer_id": officer.id,
                    "decision_reason": "Stable salaried income and clean repayment capacity.",
                    "age_hours": 144.0,
                },
                {
                    "customer": cust1,
                    "loan_purpose": "Vehicle",
                    "amount_requested": 450000.0,
                    "tenure_months": 36,
                    "monthly_income": 95000.0,
                    "employment_type": "Salaried",
                    "years_employed": 6.0,
                    "age": 32,
                    "status": "submitted",
                    "officer_id": None,
                    "decision_reason": None,
                    "age_hours": 228.0,  # 12h left -> escalated (<=24h)
                },
                {
                    "customer": cust2,
                    "loan_purpose": "Education",
                    "amount_requested": 600000.0,
                    "tenure_months": 48,
                    "monthly_income": 42000.0,
                    "employment_type": "Salaried",
                    "years_employed": 2.5,
                    "age": 25,
                    "status": "under_review",
                    "officer_id": officer.id,
                    "decision_reason": None,
                    "age_hours": 192.0,  # 48h left -> at_risk (<=72h)
                },
                {
                    "customer": cust2,
                    "loan_purpose": "Personal",
                    "amount_requested": 300000.0,
                    "tenure_months": 24,
                    "monthly_income": 22000.0,
                    "employment_type": "Self-Employed",
                    "years_employed": 1.0,
                    "age": 24,
                    "status": "rejected",
                    "officer_id": officer.id,
                    "decision_reason": "Monthly income insufficient relative to requested EMI.",
                    "age_hours": 120.0,
                },
                {
                    "customer": cust3,
                    "loan_purpose": "Business",
                    "amount_requested": 1200000.0,
                    "tenure_months": 84,
                    "monthly_income": 110000.0,
                    "employment_type": "Business Owner",
                    "years_employed": 8.0,
                    "age": 39,
                    "status": "under_review",
                    "officer_id": officer.id,
                    "decision_reason": None,
                    "age_hours": 256.0,  # 16h overdue -> breached
                },
                {
                    "customer": cust3,
                    "loan_purpose": "Personal",
                    "amount_requested": 100000.0,
                    "tenure_months": 12,
                    "monthly_income": 110000.0,
                    "employment_type": "Business Owner",
                    "years_employed": 8.0,
                    "age": 39,
                    "status": "submitted",
                    "officer_id": None,
                    "decision_reason": None,
                    "age_hours": 18.0,  # 222h left -> on_track
                },
            ]

            for spec in sample_specs:
                customer = spec["customer"]
                created_at = now - timedelta(hours=spec["age_hours"])
                app_row = Application(
                    customer_id=customer.id,
                    loan_purpose=spec["loan_purpose"],
                    amount_requested=spec["amount_requested"],
                    tenure_months=spec["tenure_months"],
                    monthly_income=spec["monthly_income"],
                    employment_type=spec["employment_type"],
                    years_employed=spec["years_employed"],
                    age=spec["age"],
                    status=spec["status"],
                    officer_id=spec["officer_id"],
                    decision_reason=spec["decision_reason"],
                    created_at=created_at,
                    updated_at=created_at,
                )
                db.add(app_row)
                db.flush()

                tamper_res = check_documents(app_row.id)
                app_row.tamper_score = tamper_res.get("tamper_score")
                risk_res = score_risk(
                    {
                        "application_id": app_row.id,
                        "amount_requested": app_row.amount_requested,
                        "tenure_months": app_row.tenure_months,
                        "monthly_income": app_row.monthly_income,
                        "employment_type": app_row.employment_type,
                        "years_employed": app_row.years_employed,
                        "age": app_row.age,
                    }
                )
                app_row.risk_score = risk_res.get("risk_score")
                rate = get_interest_rate(app_row.risk_score, app_row.tenure_months)
                app_row.interest_rate = rate

                summary = build_emi_schedule(
                    app_row.amount_requested, rate, app_row.tenure_months
                )
                app_row.emi = summary.emi
                ensure_application_sla_fields(app_row, now=now)
                app_row.priority_score = compute_priority(app_row, now=now)
                app_row.last_ranked_at = now

                for row in summary.schedule:
                    db.add(
                        EMISchedule(
                            application_id=app_row.id,
                            month_no=row.month_no,
                            opening_balance=row.opening_balance,
                            emi=row.emi,
                            interest_part=row.interest_part,
                            principal_part=row.principal_part,
                            closing_balance=row.closing_balance,
                        )
                    )

                write_audit(
                    db,
                    action="application_submitted",
                    user_id=customer.id,
                    application_id=app_row.id,
                    new_value=f"status=submitted;amount={app_row.amount_requested:.2f}",
                )
                if app_row.status in ("under_review", "approved", "rejected"):
                    write_audit(
                        db,
                        action="status_changed",
                        user_id=officer.id,
                        application_id=app_row.id,
                        old_value="submitted",
                        new_value="under_review",
                    )
                if app_row.status in ("approved", "rejected"):
                    write_audit(
                        db,
                        action="decision_made",
                        user_id=officer.id,
                        application_id=app_row.id,
                        old_value="under_review",
                        new_value=f"{app_row.status}: {app_row.decision_reason}",
                    )

        db.commit()
        rerank_pending_applications(db, now=now)
        print("Seed completed successfully.")


if __name__ == "__main__":
    seed()
