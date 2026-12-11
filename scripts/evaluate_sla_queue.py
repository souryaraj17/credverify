"""Evaluate CredVerify SLA Priority Queue vs FIFO using BPI Challenge 2012 benchmarks.

Usage:
    python scripts/evaluate_sla_queue.py
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path
import random
import statistics
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.models import Application  # noqa: E402
from app.services.sla_queue import SLAPriorityQueue, compute_sla_deadline  # noqa: E402

BPI_DECISION_CSV = ROOT_DIR.parent.parent / "SLA queue" / "outputs" / "decision_times.csv"


def _load_bpi_sample_stats() -> dict[str, float]:
    """Read summary stats from the BPI Challenge 2012 decision_times.csv if available."""
    if not BPI_DECISION_CSV.is_file():
        return {}

    approved_days: list[float] = []
    declined_days: list[float] = []
    with BPI_DECISION_CSV.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            days = float(row["decision_time_days"])
            if row["decision"] == "A_APPROVED":
                approved_days.append(days)
            elif row["decision"] == "A_DECLINED":
                declined_days.append(days)

    return {
        "bpi_approved_count": len(approved_days),
        "bpi_approved_median_days": round(statistics.median(approved_days), 2) if approved_days else 0.0,
        "bpi_approved_10d_breach_pct": round(
            100.0 * sum(1 for d in approved_days if d > 10.0) / max(len(approved_days), 1), 2
        ),
        "bpi_declined_count": len(declined_days),
    }


def _generate_synthetic_workload(count: int = 200, seed: int = 42) -> list[dict]:
    """Generate a capacity-constrained loan backlog with mixed SLA windows, risk, and amounts."""
    rng = random.Random(seed)
    base_time = datetime(2026, 1, 1, 9, 0, 0)
    items: list[dict] = []

    for idx in range(1, count + 1):
        # Burst arrivals over 6 days creating realistic officer backlog
        arrival = base_time + timedelta(hours=rng.uniform(0, 6 * 24))
        # Mix of urgent 48h/72h, standard 120h (5d), and 240h (10d) SLAs
        sla_hours = rng.choice([48.0, 72.0, 120.0, 240.0])
        _, deadline = compute_sla_deadline(arrival, sla_hours=sla_hours)
        amount = rng.choice([150_000.0, 350_000.0, 600_000.0, 1_200_000.0, 2_000_000.0])
        income = rng.uniform(30_000.0, 140_000.0)
        risk_score = round(rng.uniform(0.05, 0.85), 3)
        service_hours = rng.uniform(1.0, 3.0)  # officer review effort

        app = Application(
            id=idx,
            customer_id=1,
            loan_purpose=rng.choice(["Personal", "Vehicle", "Education", "Home", "Business"]),
            amount_requested=amount,
            tenure_months=rng.choice([12, 24, 36, 48, 60]),
            monthly_income=income,
            employment_type="Salaried",
            years_employed=4.0,
            age=30,
            status="submitted",
            risk_score=risk_score,
            sla_hours=sla_hours,
            sla_deadline=deadline,
            created_at=arrival,
        )
        items.append({"app": app, "service_hours": service_hours})
    return items


def simulate(policy: str, workload: list[dict], officers: int = 2) -> dict[str, float]:
    """Simulate queue processing under 'fifo' or 'sla_heap' with fixed officer capacity."""
    remaining = list(workload)
    officer_free_at = [workload[0]["app"].created_at for _ in range(officers)]
    # Start officers at earliest arrival
    earliest = min(item["app"].created_at for item in workload)
    officer_free_at = [earliest for _ in range(officers)]

    wait_hours: list[float] = []
    breaches = 0
    high_risk_breaches = 0
    high_risk_total = 0

    while remaining:
        # Next available officer slot
        officer_idx = min(range(officers), key=lambda i: officer_free_at[i])
        now = officer_free_at[officer_idx]

        available = [item for item in remaining if item["app"].created_at <= now]
        if not available:
            next_arrival = min(item["app"].created_at for item in remaining)
            officer_free_at[officer_idx] = next_arrival
            now = next_arrival
            available = [item for item in remaining if item["app"].created_at <= now]

        if policy == "fifo":
            chosen = min(available, key=lambda item: (item["app"].created_at, item["app"].id))
        else:
            ranked = SLAPriorityQueue.rank_applications([item["app"] for item in available], now=now)
            chosen_id = ranked[0].application.id
            chosen = next(item for item in available if item["app"].id == chosen_id)

        remaining.remove(chosen)
        app = chosen["app"]
        start_time = max(now, app.created_at)
        finish_time = start_time + timedelta(hours=chosen["service_hours"])
        officer_free_at[officer_idx] = finish_time

        wait_h = (start_time - app.created_at).total_seconds() / 3600.0
        wait_hours.append(wait_h)

        is_high_risk = (app.risk_score or 0.0) >= 0.6
        if is_high_risk:
            high_risk_total += 1

        if finish_time > app.sla_deadline:
            breaches += 1
            if is_high_risk:
                high_risk_breaches += 1

    sorted_waits = sorted(wait_hours)
    p90_idx = min(len(sorted_waits) - 1, int(0.90 * len(sorted_waits)))
    return {
        "total": len(workload),
        "breaches": breaches,
        "breach_rate_pct": round(100.0 * breaches / len(workload), 2),
        "high_risk_breach_pct": round(
            100.0 * high_risk_breaches / max(high_risk_total, 1), 2
        ),
        "avg_wait_hours": round(statistics.mean(wait_hours), 2),
        "p90_wait_hours": round(sorted_waits[p90_idx], 2),
    }


def main() -> None:
    bpi_stats = _load_bpi_sample_stats()
    if bpi_stats:
        print("BPI Challenge 2012 Empirical Baseline:")
        print(
            f"  Approved apps: {bpi_stats['bpi_approved_count']} | "
            f"Median decision: {bpi_stats['bpi_approved_median_days']} days | "
            f"10-day SLA breaches: {bpi_stats['bpi_approved_10d_breach_pct']}%"
        )
        print()

    workload = _generate_synthetic_workload(count=200, seed=42)
    fifo_res = simulate("fifo", workload, officers=2)
    sla_res = simulate("sla_heap", workload, officers=2)

    print("CredVerify Queue Evaluation (200 Applications, 2 Officers):")
    print(f"  FIFO Baseline    -> Breaches: {fifo_res['breaches']}/{fifo_res['total']} "
          f"({fifo_res['breach_rate_pct']}%), High-Risk Breaches: {fifo_res['high_risk_breach_pct']}%, "
          f"Avg Wait: {fifo_res['avg_wait_hours']}h, P90 Wait: {fifo_res['p90_wait_hours']}h")
    print(f"  SLA Heap Queue   -> Breaches: {sla_res['breaches']}/{sla_res['total']} "
          f"({sla_res['breach_rate_pct']}%), High-Risk Breaches: {sla_res['high_risk_breach_pct']}%, "
          f"Avg Wait: {sla_res['avg_wait_hours']}h, P90 Wait: {sla_res['p90_wait_hours']}h")


if __name__ == "__main__":
    main()
