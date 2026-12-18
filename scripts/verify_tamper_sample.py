"""Quick verification script: runs one untampered and one tampered salary slip through the detector."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.tamper_detection import detect_document_tampering  # noqa: E402
from train_tamper_model import resolve_dataset_dirs  # noqa: E402


def main() -> None:
    untampered_dir, tampered_dir = resolve_dataset_dirs()
    untampered_sample = sorted(untampered_dir.glob("*.pdf"))[0]
    tampered_sample = sorted(tampered_dir.glob("*.pdf"))[0]

    untampered_result = detect_document_tampering(untampered_sample, doc_type="salary_slip")
    tampered_result = detect_document_tampering(tampered_sample, doc_type="salary_slip")

    print("=== UNTAMPERED SALARY SLIP ===")
    print(json.dumps(untampered_result, indent=2))
    print("\n=== TAMPERED SALARY SLIP ===")
    print(json.dumps(tampered_result, indent=2))

    assert untampered_result["status"] == "UNTAMPERED", f"Expected UNTAMPERED, got {untampered_result}"
    assert tampered_result["status"] == "TAMPERED", f"Expected TAMPERED, got {tampered_result}"
    assert tampered_result["tamper_score"] > untampered_result["tamper_score"]
    print("\nVerification PASSED: Untampered and tampered salary slips are cleanly separated.")


if __name__ == "__main__":
    main()
