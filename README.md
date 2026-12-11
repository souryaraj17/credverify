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

2. **ML Credit Risk Model (`app/services/extensions.py` -> `score_risk`)**:
   - Currently returns `{"risk_score": None, "reasons": []}` right after `check_documents` in `POST /apply`.
   - Plug in the trained Logistic Regression / XGBoost model + SHAP explanations here, persisting `applications.risk_score`.

3. **Dynamic Interest Rate Engine (`app/services/extensions.py` -> `get_interest_rate` & `get_interest_rate_breakdown`)**:
   - Currently returns `DEFAULT_ANNUAL_RATE` (`11.0`) when `risk_score is None`.
   - Plug in risk-band pricing (`base_rate + risk_premium + tenure_adjustment`) in `get_interest_rate_breakdown`; `POST /apply` feeds the returned rate directly into `build_emi_schedule`, stores `risk_band` / `rate_breakdown_json` when `is_dynamic=True`, and Feature 3's `compute_priority` automatically uses the resulting `risk_score`.

4. **SLA Priority Queue (`app/services/sla_queue.py`, `app/services/scheduler.py`, `app/routers/officer.py`)**:
   - **Active (Feature 3)**: Ranks pending applications (`submitted`, `under_review`) via `heapq` (`SLAPriorityQueue`) combining time remaining (`60%`), risk score (`25%`, using ML `risk_score` when Feature 2 is present or a deterministic income-ratio proxy until then), and loan amount (`15%`).
   - Calibrated with a 10-day (`240h`) baseline SLA from the BPI Challenge 2012 analysis (`SLA queue/`), with `at_risk` (`<=72h`), `escalated` (`<=24h`), and `breached` (`<=0h`) thresholds.
   - `APScheduler` (`BackgroundScheduler`) re-ranks pending applications periodically and logs one-time `sla_escalated` / `sla_breached` audit events.
   - Compare SLA Priority vs FIFO directly in `/officer/applications`, trigger manual re-ranking via `POST /officer/applications/rerank`, or run the benchmark script:
     ```bash
     python scripts/evaluate_sla_queue.py
     ```
