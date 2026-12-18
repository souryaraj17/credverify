"""Clean public facade for single-document tampering detection and credential flagging."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from app.services.tamper_detection.scorer import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SUSPICIOUS_THRESHOLD,
    FEATURE_COLUMNS,
    analyze_document_file,
    extract_document_features,
    load_tamper_model,
)


def detect_document_tampering(
    file_path: str | Path,
    *,
    doc_type: str = "salary_slip",
    applicant_data: Optional[dict[str, Any]] = None,
    save_heatmap: bool = False,
    model_path: Optional[Path] = None,
    threshold: float = DEFAULT_SUSPICIOUS_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate a salary slip or ID proof and return a structured tampering report.

    Returns:
        {
            "file": str,
            "status": "TAMPERED" | "UNTAMPERED",
            "tamper_score": float (0-100),
            "scoring_mode": "ml_model" | "heuristic_fallback",
            "flagged_metadata": [{"field", "value", "reason", ...}],
            "flagged_credentials": [{"field_text", "context_line", "page", "reason", ...}],
            "sub_scores": {...},
            "reasons": [...],
        }
    """
    path = Path(file_path)
    full = analyze_document_file(
        path,
        doc_type=doc_type,
        applicant_data=applicant_data,
        save_heatmap=save_heatmap,
        use_ml_model=True,
        model_path=model_path or DEFAULT_MODEL_PATH,
        suspicious_threshold=threshold,
    )
    return {
        "file": path.name,
        "status": full["status"],
        "tamper_score": full["tamper_score"],
        "scoring_mode": full["scoring_mode"],
        "flagged_metadata": full["flagged_metadata"],
        "flagged_credentials": full["flagged_credentials"],
        "sub_scores": full["sub_scores"],
        "reasons": full["reasons"],
    }


__all__ = [
    "DEFAULT_MODEL_PATH",
    "FEATURE_COLUMNS",
    "detect_document_tampering",
    "extract_document_features",
    "load_tamper_model",
]
