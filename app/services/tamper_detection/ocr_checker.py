"""OCR text extraction and cross-document consistency checker (pytesseract + rapidfuzz)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
from typing import Any, Optional

from PIL import Image
import pymupdf
import pytesseract
from rapidfuzz import fuzz

# Common Windows fallback location when tesseract is installed outside PATH
_WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

NAME_RE = re.compile(
    r"(?:Employee\s+Name|Account\s+Holder|Applicant\s+Name|Full\s+Name|Name)\s*[:\-]\s*([A-Za-z][A-Za-z\s\.]{1,60})",
    re.IGNORECASE,
)
DOB_RE = re.compile(
    r"(?:DOB|Date\s+of\s+Birth|Birth\s+Date)\s*[:\-]\s*(\d{2,4}[-/]\d{2}[-/]\d{2,4})",
    re.IGNORECASE,
)
INCOME_RE = re.compile(
    r"(?:Net\s+Salary|Net\s+Pay|Monthly\s+Income|Monthly\s+Salary|Gross\s+Salary|Closing\s+Balance|Salary)\s*[:\-]?\s*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
ID_RE = re.compile(
    r"(?:PAN|ID\s*(?:No|Number)|Employee\s*ID)\s*[:\-]\s*([A-Z0-9\-]{5,20})",
    re.IGNORECASE,
)
PAN_RE = re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b")


def is_tesseract_available() -> bool:
    """Return True if a Tesseract OCR binary can be located on PATH or standard path."""
    cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    if cmd and Path(cmd).is_file():
        return True
    if shutil.which(str(cmd or "tesseract")):
        return True
    if os.name == "nt" and _WINDOWS_TESSERACT.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(_WINDOWS_TESSERACT)
        return True
    return False


def _extract_text_from_file(file_path: Path) -> tuple[str, bool, list[str]]:
    """Extract text via PyMuPDF (PDFs) and/or pytesseract (images/scanned PDFs)."""
    warnings: list[str] = []
    ext = file_path.suffix.lower()
    text_parts: list[str] = []
    ocr_used = False

    if ext == ".pdf":
        try:
            with pymupdf.open(str(file_path)) as doc:
                for page in doc:
                    txt = page.get_text("text") or ""
                    if txt.strip():
                        text_parts.append(txt)
                if not "".join(text_parts).strip() and doc.page_count > 0:
                    if is_tesseract_available():
                        pix = doc.load_page(0).get_pixmap(dpi=150, alpha=False)
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        ocr_txt = pytesseract.image_to_string(img)
                        if ocr_txt.strip():
                            text_parts.append(ocr_txt)
                        ocr_used = True
                    else:
                        warnings.append(
                            "Tesseract OCR binary unavailable; scanned PDF text could not be OCR'd."
                        )
                else:
                    ocr_used = True
        except Exception as exc:
            warnings.append(f"Could not extract text from PDF ({exc}).")
        return "\n".join(text_parts), ocr_used, warnings

    # Image file
    if not is_tesseract_available():
        warnings.append("Tesseract OCR binary not installed; image OCR skipped gracefully.")
        return "", False, warnings

    try:
        with Image.open(str(file_path)) as img:
            rgb = img.convert("RGB")
            ocr_txt = pytesseract.image_to_string(rgb)
            return ocr_txt, True, warnings
    except Exception as exc:
        warnings.append(f"pytesseract OCR failed ({exc}).")
        return "", False, warnings


def parse_document_fields(raw_text: str) -> dict[str, Any]:
    """Parse applicant name, DOB, monthly income/salary, and ID/PAN from document text."""
    extracted: dict[str, Any] = {
        "name": None,
        "dob": None,
        "monthly_income": None,
        "id_number": None,
    }
    if not raw_text:
        return extracted

    name_match = NAME_RE.search(raw_text)
    if name_match:
        # Stop at newline or common adjacent labels
        raw_name = name_match.group(1).splitlines()[0].strip()
        raw_name = re.split(r"\s{2,}|\b(?:DOB|PAN|ID|Salary|Month|Emp)\b", raw_name, maxsplit=1)[0].strip()
        if raw_name:
            extracted["name"] = raw_name

    dob_match = DOB_RE.search(raw_text)
    if dob_match:
        extracted["dob"] = dob_match.group(1).strip()

    income_match = INCOME_RE.search(raw_text)
    if income_match:
        num_str = income_match.group(1).replace(",", "").strip()
        try:
            extracted["monthly_income"] = float(num_str)
        except ValueError:
            pass

    pan_match = PAN_RE.search(raw_text)
    if pan_match:
        extracted["id_number"] = pan_match.group(1).strip()
    else:
        id_match = ID_RE.search(raw_text)
        if id_match:
            extracted["id_number"] = id_match.group(1).strip()

    return extracted


def check_ocr_consistency(
    file_path: str | Path,
    applicant_data: Optional[dict[str, Any]] = None,
    *,
    income_tolerance_ratio: float = 0.15,
    name_similarity_threshold: float = 75.0,
) -> dict[str, Any]:
    """Extract document text fields and cross-check against applicant-entered values."""
    path = Path(file_path)
    if not path.is_file():
        return {
            "ocr_mismatch_score": 0.0,
            "ocr_available": False,
            "extracted": {},
            "mismatches": [],
            "reasons": [],
            "warnings": ["File missing during OCR check."],
        }

    raw_text, ocr_available, warnings = _extract_text_from_file(path)
    extracted = parse_document_fields(raw_text)
    applicant = applicant_data or {}

    mismatches: list[dict[str, Any]] = []
    reasons: list[str] = []
    score = 0.0

    expected_name = str(applicant.get("full_name") or applicant.get("name") or "").strip()
    extracted_name = str(extracted.get("name") or "").strip()
    if expected_name and extracted_name:
        similarity = float(fuzz.token_sort_ratio(expected_name.lower(), extracted_name.lower()))
        if similarity < name_similarity_threshold:
            penalty = min(50.0, (name_similarity_threshold - similarity) * 1.2 + 20.0)
            score += penalty
            mismatches.append(
                {
                    "field": "full_name",
                    "entered": expected_name,
                    "extracted": extracted_name,
                    "similarity": round(similarity, 1),
                }
            )
            reasons.append(
                f"Document name '{extracted_name}' differs from applicant name '{expected_name}' "
                f"(similarity {similarity:.0f}%)."
            )

    expected_income = applicant.get("monthly_income")
    extracted_income = extracted.get("monthly_income")
    if expected_income is not None and extracted_income is not None:
        try:
            exp_val = float(expected_income)
            ext_val = float(extracted_income)
            if exp_val > 0:
                rel_diff = abs(ext_val - exp_val) / exp_val
                if rel_diff > income_tolerance_ratio:
                    penalty = min(65.0, rel_diff * 85.0 + 15.0)
                    score += penalty
                    mismatches.append(
                        {
                            "field": "monthly_income",
                            "entered": round(exp_val, 2),
                            "extracted": round(ext_val, 2),
                            "diff_pct": round(rel_diff * 100.0, 1),
                        }
                    )
                    reasons.append(
                        f"Document salary/income ({ext_val:,.0f}) mismatches declared monthly income "
                        f"({exp_val:,.0f}) by {rel_diff * 100:.1f}%."
                    )
        except (TypeError, ValueError):
            pass

    expected_dob = str(applicant.get("dob") or "").strip()
    extracted_dob = str(extracted.get("dob") or "").strip()
    if expected_dob and extracted_dob and expected_dob != extracted_dob:
        score += 30.0
        mismatches.append(
            {
                "field": "dob",
                "entered": expected_dob,
                "extracted": extracted_dob,
            }
        )
        reasons.append(f"Document DOB '{extracted_dob}' mismatches declared DOB '{expected_dob}'.")

    return {
        "ocr_mismatch_score": round(min(100.0, score), 2),
        "ocr_available": ocr_available,
        "extracted": extracted,
        "mismatches": mismatches,
        "reasons": reasons,
        "warnings": warnings,
    }
