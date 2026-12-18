"""Feature 1: Document Tampering Detection & Duplicate Check package."""

from app.services.tamper_detection.duplicate_checker import check_duplicate_applications
from app.services.tamper_detection.ela_analyzer import run_ela
from app.services.tamper_detection.font_checker import check_pdf_fonts
from app.services.tamper_detection.metadata_checker import check_metadata
from app.services.tamper_detection.ocr_checker import check_ocr_consistency
from app.services.tamper_detection.scorer import (
    DEFAULT_SUSPICIOUS_THRESHOLD,
    FEATURE_COLUMNS,
    analyze_application_documents,
    analyze_document_file,
    clear_tamper_model_cache,
    compute_heuristic_tamper_score,
    extract_document_features,
    load_tamper_model,
)
from app.services.tamper_detection.tamper_detector import detect_document_tampering

__all__ = [
    "DEFAULT_SUSPICIOUS_THRESHOLD",
    "FEATURE_COLUMNS",
    "analyze_application_documents",
    "analyze_document_file",
    "check_duplicate_applications",
    "check_metadata",
    "check_ocr_consistency",
    "clear_tamper_model_cache",
    "compute_heuristic_tamper_score",
    "detect_document_tampering",
    "extract_document_features",
    "load_tamper_model",
    "run_ela",
    "check_pdf_fonts",
]
