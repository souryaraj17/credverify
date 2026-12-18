"""Orchestrator, feature extractor, and ML/heuristic scorer for Document Tampering Detection."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any, Optional

import joblib
import pandas as pd
from sqlalchemy.orm import Session

from app.services.storage import FileValidationError, resolve_stored_path
from app.services.tamper_detection.duplicate_checker import check_duplicate_applications
from app.services.tamper_detection.ela_analyzer import run_ela
from app.services.tamper_detection.font_checker import check_pdf_fonts
from app.services.tamper_detection.metadata_checker import check_metadata
from app.services.tamper_detection.ocr_checker import check_ocr_consistency

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "tamper_model.joblib"

FEATURE_COLUMNS: list[str] = [
    "metadata_score",
    "has_editor_tag",
    "date_anomaly",
    "missing_metadata",
    "missing_metadata_count",
    "trailer_id_mismatch",
    "trailer_id_missing",
    "incremental_saves",
    "is_rasterized_pdf",
    "ela_mean",
    "ela_std",
    "ela_max",
    "ela_high_diff_ratio",
    "font_anomaly_score",
    "flagged_credential_count",
    "ocr_mismatch_score",
]

BINARY_FEATURES: set[str] = {
    "has_editor_tag",
    "date_anomaly",
    "missing_metadata",
    "trailer_id_mismatch",
    "trailer_id_missing",
    "is_rasterized_pdf",
}

DEFAULT_SUSPICIOUS_THRESHOLD = 50.0

_MODEL_LOCK = Lock()
_CACHED_BUNDLE: Optional[dict[str, Any]] = None
_CACHED_MODEL_PATH: Optional[str] = None


def clear_tamper_model_cache() -> None:
    """Clear the cached ML tamper bundle (useful in tests or after retraining)."""
    global _CACHED_BUNDLE, _CACHED_MODEL_PATH
    with _MODEL_LOCK:
        _CACHED_BUNDLE = None
        _CACHED_MODEL_PATH = None


def load_tamper_model(model_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Load and cache the trained joblib tamper model bundle if it exists."""
    global _CACHED_BUNDLE, _CACHED_MODEL_PATH
    target = (model_path or DEFAULT_MODEL_PATH).resolve()
    target_str = str(target)

    with _MODEL_LOCK:
        if _CACHED_BUNDLE is not None and _CACHED_MODEL_PATH == target_str:
            return _CACHED_BUNDLE
        if not target.is_file():
            return None
        try:
            loaded = joblib.load(target)
            if isinstance(loaded, dict) and "pipeline" in loaded:
                _CACHED_BUNDLE = loaded
                _CACHED_MODEL_PATH = target_str
                return _CACHED_BUNDLE
            bundle = {"pipeline": loaded, "feature_columns": list(FEATURE_COLUMNS)}
            _CACHED_BUNDLE = bundle
            _CACHED_MODEL_PATH = target_str
            return _CACHED_BUNDLE
        except Exception:
            return None


def compute_heuristic_tamper_score(features: dict[str, Any]) -> float:
    """Weighted deterministic fallback tamper score in [0.0, 100.0]."""
    meta_s = float(features.get("metadata_score") or 0.0)
    ela_s = float(features.get("ela_score") or 0.0)
    font_s = float(features.get("font_anomaly_score") or 0.0)
    ocr_s = float(features.get("ocr_mismatch_score") or 0.0)

    weighted = 0.35 * meta_s + 0.20 * ela_s + 0.20 * font_s + 0.25 * ocr_s
    peak = max(meta_s * 0.90, font_s * 0.85, ocr_s * 0.90, ela_s * 0.80)
    return round(min(100.0, max(weighted, peak)), 2)


def _predict_with_bundle(bundle: dict[str, Any], features: dict[str, Any]) -> float:
    """Predict tamper probability [0, 1] with preserved column ordering and scale to 0-100."""
    cols = list(bundle.get("feature_columns") or FEATURE_COLUMNS)
    row = {
        col: (int(bool(features.get(col))) if col in BINARY_FEATURES else float(features.get(col) or 0.0))
        for col in cols
    }
    frame = pd.DataFrame([row], columns=cols)
    pipeline = bundle["pipeline"]
    if hasattr(pipeline, "predict_proba"):
        prob = float(pipeline.predict_proba(frame)[0][1])
    else:
        prob = float(pipeline.predict(frame)[0])
    return round(min(100.0, max(0.0, prob * 100.0)), 2)


def _build_flagged_credentials(
    meta_res: dict[str, Any],
    font_res: dict[str, Any],
    ocr_res: dict[str, Any],
    *,
    doc_type: str = "document",
) -> list[dict[str, Any]]:
    """Combine font/style span anomalies, OCR mismatches, and rasterized-layer warnings."""
    flagged: list[dict[str, Any]] = []

    for item in font_res.get("flagged_credentials") or []:
        flagged.append(
            {
                "doc_type": doc_type,
                "field_text": item.get("field_text", ""),
                "context_line": item.get("context_line", ""),
                "page": item.get("page", 1),
                "source": "pdf_style_anomaly",
                "reason": item.get("reason", "Font or style deviates from dominant document style."),
            }
        )

    for mm in ocr_res.get("mismatches") or []:
        field_name = str(mm.get("field") or "credential")
        extracted_val = mm.get("extracted")
        entered_val = mm.get("entered")
        reason = mm.get("reason") or (
            f"Document {field_name} ({extracted_val}) does not match declared value ({entered_val})."
        )
        flagged.append(
            {
                "doc_type": doc_type,
                "field_text": f"{field_name}: {extracted_val}",
                "context_line": f"Declared: {entered_val} | Document: {extracted_val}",
                "page": 1,
                "source": "ocr_mismatch",
                "reason": reason,
            }
        )

    if meta_res.get("is_rasterized_pdf") and not flagged:
        flagged.append(
            {
                "doc_type": doc_type,
                "field_text": "All PDF text fields (flattened image)",
                "context_line": "PDF contains 0 selectable text characters",
                "page": 1,
                "source": "rasterized_pdf",
                "reason": (
                    "All credential fields were flattened into a raster image, stripping vector text "
                    "and preventing native text verification."
                ),
            }
        )

    return flagged


def extract_document_features(
    file_path: str | Path,
    *,
    doc_type: str = "document",
    applicant_data: Optional[dict[str, Any]] = None,
    ela_output_dir: Optional[str | Path] = None,
    save_heatmap: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extract the consistent numerical feature vector plus raw forensic sub-reports."""
    path = Path(file_path)
    meta_res = check_metadata(path)
    ela_res = run_ela(path, output_dir=ela_output_dir, save_heatmap=save_heatmap)
    font_res = check_pdf_fonts(path)
    ocr_res = check_ocr_consistency(path, applicant_data=applicant_data)

    flagged_creds = _build_flagged_credentials(meta_res, font_res, ocr_res, doc_type=doc_type)

    features = {
        "doc_type": doc_type,
        "metadata_score": meta_res["metadata_score"],
        "has_editor_tag": int(bool(meta_res["has_editor_tag"])),
        "date_anomaly": int(bool(meta_res["date_anomaly"])),
        "missing_metadata": int(bool(meta_res["missing_metadata"])),
        "missing_metadata_count": int(meta_res.get("missing_metadata_count") or 0),
        "trailer_id_mismatch": int(bool(meta_res.get("trailer_id_mismatch"))),
        "trailer_id_missing": int(bool(meta_res.get("trailer_id_missing"))),
        "incremental_saves": int(meta_res.get("incremental_saves") or 0),
        "is_rasterized_pdf": int(bool(meta_res.get("is_rasterized_pdf"))),
        "ela_mean": ela_res["ela_mean"],
        "ela_std": ela_res["ela_std"],
        "ela_max": ela_res["ela_max"],
        "ela_high_diff_ratio": ela_res["ela_high_diff_ratio"],
        "ela_score": ela_res["ela_score"],
        "font_anomaly_score": font_res["font_anomaly_score"],
        "flagged_credential_count": len(flagged_creds),
        "ocr_mismatch_score": ocr_res["ocr_mismatch_score"],
    }
    return features, meta_res, ela_res, font_res, ocr_res


def analyze_document_file(
    file_path: str | Path,
    *,
    doc_type: str = "document",
    applicant_data: Optional[dict[str, Any]] = None,
    ela_output_dir: Optional[str | Path] = None,
    save_heatmap: bool = True,
    use_ml_model: bool = True,
    model_path: Optional[Path] = None,
    suspicious_threshold: float = DEFAULT_SUSPICIOUS_THRESHOLD,
) -> dict[str, Any]:
    """Run all forensic extractors on a single document and return structured tamper verdict."""
    features, meta_res, ela_res, font_res, ocr_res = extract_document_features(
        file_path,
        doc_type=doc_type,
        applicant_data=applicant_data,
        ela_output_dir=ela_output_dir,
        save_heatmap=save_heatmap,
    )
    flagged_metadata = [
        {"doc_type": doc_type, **item} for item in (meta_res.get("flagged_metadata") or [])
    ]
    flagged_credentials = _build_flagged_credentials(meta_res, font_res, ocr_res, doc_type=doc_type)

    heuristic_score = compute_heuristic_tamper_score(features)
    bundle = load_tamper_model(model_path) if use_ml_model else None

    if bundle is not None:
        ml_score = _predict_with_bundle(bundle, features)
        # Hybrid guard: preserve strong unambiguous forensic/OCR/metadata signals alongside ML probability
        strong_forensic_signal = (
            ocr_res["ocr_mismatch_score"] >= 50.0
            or (meta_res["has_editor_tag"] and (meta_res["date_anomaly"] or font_res["font_anomaly_score"] >= 35.0))
            or meta_res.get("trailer_id_mismatch")
            or (meta_res.get("incremental_saves", 1) > 1 and meta_res["has_editor_tag"])
        )
        tamper_score = round(max(ml_score, heuristic_score), 2) if strong_forensic_signal else ml_score
        scoring_mode = "ml_model"
    else:
        tamper_score = heuristic_score
        scoring_mode = "heuristic_fallback"

    reasons: list[str] = []
    for chunk in (meta_res["reasons"], ela_res["reasons"], font_res["reasons"], ocr_res["reasons"]):
        for r in chunk:
            if r not in reasons:
                reasons.append(r)

    warnings: list[str] = []
    for chunk in (meta_res["warnings"], ela_res["warnings"], font_res["warnings"], ocr_res["warnings"]):
        for w in chunk:
            if w not in warnings:
                warnings.append(w)

    is_suspicious = tamper_score >= suspicious_threshold
    status_label = "TAMPERED" if is_suspicious else "UNTAMPERED"
    routing_decision = "MANUAL_REVIEW" if is_suspicious else "CLEAN"

    return {
        "doc_type": doc_type,
        "status": status_label,
        "tamper_score": tamper_score,
        "is_suspicious": is_suspicious,
        "routing_decision": routing_decision,
        "scoring_mode": scoring_mode,
        "flagged_metadata": flagged_metadata,
        "flagged_credentials": flagged_credentials,
        "sub_scores": {
            "metadata_score": meta_res["metadata_score"],
            "ela_score": ela_res["ela_score"],
            "font_anomaly_score": font_res["font_anomaly_score"],
            "ocr_mismatch_score": ocr_res["ocr_mismatch_score"],
        },
        "features": features,
        "metadata": meta_res,
        "ela": ela_res,
        "fonts": font_res,
        "ocr": ocr_res,
        "ela_image_path": ela_res["ela_image_path"],
        "reasons": reasons,
        "warnings": warnings,
    }


def analyze_application_documents(
    application_id: int,
    documents: list[Any],
    *,
    applicant_data: Optional[dict[str, Any]] = None,
    db: Optional[Session] = None,
    ela_output_dir: Optional[str | Path] = None,
    use_ml_model: bool = True,
    model_path: Optional[Path] = None,
    suspicious_threshold: float = DEFAULT_SUSPICIOUS_THRESHOLD,
) -> dict[str, Any]:
    """Run tamper analysis on all documents for `application_id` plus duplicate detection."""
    doc_results: list[dict[str, Any]] = []
    all_reasons: list[str] = []
    all_warnings: list[str] = []
    all_flagged_metadata: list[dict[str, Any]] = []
    all_flagged_credentials: list[dict[str, Any]] = []
    ela_paths_by_doc_id: dict[int, str] = {}

    merged_ocr: dict[str, Any] = {}
    ocr_comparisons: list[dict[str, Any]] = []

    best_ela_url: Optional[str] = None
    best_ela_path: Optional[str] = None
    best_ela_score = -1.0

    for doc in documents:
        doc_id = getattr(doc, "id", None)
        doc_type = getattr(doc, "doc_type", "document")
        stored_path = getattr(doc, "stored_path", "")
        try:
            resolved_path = resolve_stored_path(stored_path)
        except FileValidationError as exc:
            all_warnings.append(f"{doc_type}: {exc}")
            continue

        target_ela_dir = Path(ela_output_dir) if ela_output_dir else (resolved_path.parent / "ela")
        res = analyze_document_file(
            resolved_path,
            doc_type=doc_type,
            applicant_data=applicant_data,
            ela_output_dir=target_ela_dir,
            save_heatmap=True,
            use_ml_model=use_ml_model,
            model_path=model_path,
            suspicious_threshold=suspicious_threshold,
        )
        res["document_id"] = doc_id
        res["original_filename"] = getattr(doc, "original_filename", resolved_path.name)
        doc_results.append(res)

        if res["ela_image_path"] and doc_id is not None:
            ela_paths_by_doc_id[doc_id] = res["ela_image_path"]
            if res["tamper_score"] > best_ela_score:
                best_ela_score = res["tamper_score"]
                best_ela_url = f"/documents/{doc_id}/ela"
                best_ela_path = res["ela_image_path"]

        for fm in res.get("flagged_metadata") or []:
            all_flagged_metadata.append(
                {"document_id": doc_id, "original_filename": res["original_filename"], **fm}
            )
        for fc in res.get("flagged_credentials") or []:
            all_flagged_credentials.append(
                {"document_id": doc_id, "original_filename": res["original_filename"], **fc}
            )

        for r in res["reasons"]:
            prefixed = f"[{doc_type.replace('_', ' ').title()}] {r}"
            if prefixed not in all_reasons:
                all_reasons.append(prefixed)
        for w in res["warnings"]:
            prefixed_w = f"[{doc_type.replace('_', ' ').title()}] {w}"
            if prefixed_w not in all_warnings:
                all_warnings.append(prefixed_w)

        ext_fields = res["ocr"].get("extracted") or {}
        for k, v in ext_fields.items():
            if v is not None and not merged_ocr.get(k):
                merged_ocr[k] = v
        for mm in res["ocr"].get("mismatches") or []:
            ocr_comparisons.append({"doc_type": doc_type, **mm})

    applicant = applicant_data or {}
    duplicate_matches = check_duplicate_applications(
        db,
        application_id=application_id,
        applicant_name=str(applicant.get("full_name") or ""),
        applicant_email=str(applicant.get("email") or ""),
        customer_id=applicant.get("customer_id"),
        loan_purpose=applicant.get("loan_purpose"),
        amount_requested=applicant.get("amount_requested"),
        extracted_id_number=merged_ocr.get("id_number"),
        extracted_dob=merged_ocr.get("dob"),
    )
    if duplicate_matches:
        top_dup = duplicate_matches[0]
        dup_msg = (
            f"[Duplicate Check] Possible duplicate of Application #{top_dup['application_id']} "
            f"({'; '.join(top_dup['reasons'])})."
        )
        all_reasons.append(dup_msg)

    if doc_results:
        max_score = max(d["tamper_score"] for d in doc_results)
        avg_meta = round(sum(d["sub_scores"]["metadata_score"] for d in doc_results) / len(doc_results), 2)
        max_ela = max(d["sub_scores"]["ela_score"] for d in doc_results)
        max_font = max(d["sub_scores"]["font_anomaly_score"] for d in doc_results)
        max_ocr = max(d["sub_scores"]["ocr_mismatch_score"] for d in doc_results)
        scoring_mode = (
            "ml_model"
            if any(d["scoring_mode"] == "ml_model" for d in doc_results)
            else "heuristic_fallback"
        )
    else:
        max_score = 0.0
        avg_meta = 0.0
        max_ela = 0.0
        max_font = 0.0
        max_ocr = 0.0
        scoring_mode = "ml_model" if (use_ml_model and load_tamper_model(model_path) is not None) else "heuristic_fallback"

    duplicate_score = round(max((m["confidence"] for m in duplicate_matches), default=0.0), 2)
    is_suspicious = (max_score >= suspicious_threshold) or bool(duplicate_matches)
    status_label = "TAMPERED" if is_suspicious else "UNTAMPERED"
    routing_decision = "MANUAL_REVIEW" if is_suspicious else "CLEAN"

    return {
        "application_id": application_id,
        "status": status_label,
        "tamper_score": round(max_score, 2),
        "is_suspicious": is_suspicious,
        "routing_decision": routing_decision,
        "verdict": routing_decision,
        "scoring_mode": scoring_mode,
        "flagged_metadata": all_flagged_metadata,
        "flagged_credentials": all_flagged_credentials,
        "sub_scores": {
            "metadata_score": avg_meta,
            "ela_score": max_ela,
            "font_anomaly_score": max_font,
            "ocr_mismatch_score": max_ocr,
            "duplicate_score": duplicate_score,
            "documents": [
                {
                    "document_id": d.get("document_id"),
                    "doc_type": d["doc_type"],
                    "original_filename": d.get("original_filename"),
                    "status": d["status"],
                    "tamper_score": d["tamper_score"],
                    "routing_decision": d["routing_decision"],
                    "sub_scores": d["sub_scores"],
                    "flagged_metadata": d.get("flagged_metadata") or [],
                    "flagged_credentials": d.get("flagged_credentials") or [],
                    "ela_image_url": (
                        f"/documents/{d['document_id']}/ela"
                        if d.get("document_id") and d.get("ela_image_path")
                        else None
                    ),
                    "ela_image_path": d.get("ela_image_path"),
                    "reasons": d["reasons"],
                    "warnings": d["warnings"],
                }
                for d in doc_results
            ],
        },
        "reasons": all_reasons,
        "warnings": all_warnings,
        "ela_image_url": best_ela_url,
        "ela_image_path": best_ela_path,
        "ela_paths_by_doc_id": ela_paths_by_doc_id,
        "ocr_data": {
            "extracted": merged_ocr,
            "mismatches": ocr_comparisons,
            "entered": {
                "full_name": applicant.get("full_name"),
                "monthly_income": applicant.get("monthly_income"),
            },
        },
        "duplicate_matches": duplicate_matches,
    }
