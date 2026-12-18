# CredVerify

**CredVerify: AI-Assisted Loan Processing and Risk Verification System** (Base Foundation Build)

CredVerify is a role-based web application built with FastAPI, Jinja2, Bootstrap 5, and SQLAlchemy 2.x. It handles customer registration and authentication, loan application submission with document uploads, automated EMI calculation with full amortization schedules, officer review and approval workflows with mandatory decision reasons, and a complete audit log.

## Features in This Base Build

- **Authentication & Role-Based Access**: Customer and Officer roles, bcrypt password hashing (`passlib`), signed cookie sessions (`SessionMiddleware`), and per-session CSRF tokens on every POST form.
- **Customer Portal**: Apply for loans with salary slip, ID proof, and optional bank statement uploads (`jpg`, `jpeg`, `png`, `pdf`, max 5 MB), track status timelines, download own documents, and view monthly EMI schedules.
- **Public EMI Calculator**: Accessible at `/emi-calculator` without login, showing EMI, total interest, total payment, and the month-by-month repayment table.
- **Officer Review Queue**: View all applications (filterable by status), transition `submitted -> under_review -> approved | rejected`, download applicant documents, and inspect the latest 100 audit log entries at `/officer/audit`.

## Setup Steps

1. **Create and activate a virtual environment** (Python 3.11+):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to set a strong `SECRET_KEY` (and update `DATABASE_URL` when switching from SQLite to PostgreSQL).

4. **Seed demo users and sample applications**:
   ```bash
   python scripts/seed.py
   ```
   *(Safe to re-run; existing users and applications will not be duplicated.)*

5. **Run the development server**:
   ```bash
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000` in your browser.

## Demo Accounts

| Role | Email | Password |
| :--- | :--- | :--- |
| Officer | `officer@credverify.test` | `Officer@123` |
| Customer 1 | `ananya@credverify.test` | `Customer@123` |
| Customer 2 | `rohan@credverify.test` | `Customer@123` |
| Customer 3 | `meera@credverify.test` | `Customer@123` |

## Running Tests

```bash
pytest -v
```

## Where to Plug In Future Modules

The base architecture reserves database columns and hook functions so upcoming AI-ML and SLA modules integrate without restructuring:

1. **Document Tamper Detection (`app/services/extensions.py` -> `check_documents`)**:
   - Currently returns `{"tamper_score": None}` and is called during `POST /apply` in `app/routers/customer.py`.
   - Plug in metadata checks, Error Level Analysis (ELA), PDF font consistency, and OCR cross-checks here, returning `tamper_score` (persisted on `applications.tamper_score`).

2. **ML Credit Risk, SHAP Explainability & Anomaly Detection (`app/services/risk_engine/`)**:
   - **Active (Feature 2)**: Trains and compares calibrated **Logistic Regression** and **Random Forest** pipelines (`CalibratedClassifierCV`, stratified evaluation with ROC-AUC, Brier score, Precision, Recall, F1, Confusion Matrix) plus an `IsolationForest` multi-feature outlier detector.
   - Train or refresh model artifacts (`app/services/risk_engine/artifacts/`) anytime via:
     ```bash
     python scripts/train_risk_model.py
     ```
   - Outputs calibrated `probability_of_default`, a `0–100` AI Risk Score, top plain-English **SHAP Risk Drivers** (`shap.LinearExplainer` / `shap.TreeExplainer`), **Application Anomaly Flags** with explanations, and an advisory recommendation leaving final approval/rejection authority with the loan officer.

3. **Dynamic Interest Rate & What-If EMI Engine (`app/services/risk_engine/pricing_engine.py`, `emi_calculator.py`, `app/routers/risk_api.py`)**:
   - **Active (Feature 2)**: Personalizes annual rates via `Base Rate (8.50%) + Risk Premium (Low +0.50% | Medium +2.25% | High +4.75% | Very High +7.50%) + Tenure Adjustment (<=24m +0.00% | 25–60m +0.50% | >60m +1.00%)`.
   - Exposes `POST /api/risk/assess/{application_id}`, `GET /api/applications/{application_id}/rate-breakdown`, and non-mutating `POST /api/emi/simulate` (powering the Customer Portal's live What-If EMI & Prepayment Simulator).

4. **SLA Priority Queue (`app/services/sla_queue.py`, `app/services/scheduler.py`, `app/routers/officer.py`)**:
   - **Active (Feature 3)**: Ranks pending applications (`submitted`, `under_review`) via `heapq` (`SLAPriorityQueue`) combining time remaining (`60%`), risk score (`25%`, using ML `risk_score` when Feature 2 is present or a deterministic income-ratio proxy until then), and loan amount (`15%`).
   - Calibrated with a 10-day (`240h`) baseline SLA from the BPI Challenge 2012 analysis (`SLA queue/`), with `at_risk` (`<=72h`), `escalated` (`<=24h`), and `breached` (`<=0h`) thresholds.
   - `APScheduler` (`BackgroundScheduler`) re-ranks pending applications periodically and logs one-time `sla_escalated` / `sla_breached` audit events.
   - Compare SLA Priority vs FIFO directly in `/officer/applications`, trigger manual re-ranking via `POST /officer/applications/rerank`, or run the benchmark script:
     ```bash
     python scripts/evaluate_sla_queue.py
     ```
