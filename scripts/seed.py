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
from app.services.extensions import check_documents  # noqa: E402
from app.services.risk_engine.service import (  # noqa: E402
    apply_risk_and_pricing_to_application,
    assess_and_persist_application,
)
from app.services.sla_queue import rerank_pending_applications  # noqa: E402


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
        admin, _ = _get_or_create_user(
            db, "System Admin", "admin@credverify.test", "Admin@123", "admin"
        )
        _ = admin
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
                app_row.tamper_status = "clean"
                assessed = apply_risk_and_pricing_to_application(app_row, now=now)
                summary = assessed["emi_summary"]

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

        else:
            # Backfill Feature 2 ML risk & dynamic pricing on any pre-existing unassessed demo rows
            unassessed = db.scalars(
                select(Application).where(Application.probability_of_default.is_(None))
            ).all()
            for app_row in unassessed:
                assess_and_persist_application(
                    db, app_row, actor_user_id=officer.id, commit=False
                )

        db.commit()
        rerank_pending_applications(db, now=now)
        print("Seed completed successfully.")


if __name__ == "__main__":
    seed()
