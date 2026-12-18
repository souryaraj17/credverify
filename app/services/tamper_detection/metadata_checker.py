"""Metadata, PDF structure, and EXIF forensics checker for loan documents."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Optional

import exifread
import pymupdf
from PIL import Image

EDITING_SOFTWARE_KEYWORDS: tuple[str, ...] = (
    "photoshop",
    "adobe photoshop",
    "adobe acrobat",
    "acrobat pro",
    "gimp",
    "canva",
    "illustrator",
    "adobe illustrator",
    "pdfescape",
    "sejda",
    "smallpdf",
    "ilovepdf",
    "foxit",
    "foxit phantompdf",
    "nitro",
    "inkscape",
    "coreldraw",
    "affinity",
    "pixlr",
    "snapseed",
    "lightroom",
    "paint.net",
    "pypdf",
    "pypdf2",
    "pdftk",
    "qpdf",
    "pdf-xchange",
)

PDF_DATE_RE = re.compile(
    r"^(?:D:)?(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?"
)
PDF_TRAILER_ID_RE = re.compile(
    rb"/ID\s*\[\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*\]"
)
EXIF_DATE_FORMATS: tuple[str, ...] = (
    "%Y:%m:%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
)


def _parse_date(raw: Optional[str]) -> Optional[datetime]:
    """Parse PDF or EXIF timestamp strings into naive UTC datetimes when possible."""
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None

    for fmt in EXIF_DATE_FORMATS:
        try:
            return datetime.strptime(text[:19], fmt)
        except ValueError:
            pass

    if text.endswith("Z"):
        try:
            return datetime.fromisoformat(text[:-1]).replace(tzinfo=None)
        except ValueError:
            pass

    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        pass

    match = PDF_DATE_RE.match(text)
    if match:
        year = int(match.group(1))
        month = int(match.group(2) or 1)
        day = int(match.group(3) or 1)
        hour = int(match.group(4) or 0)
        minute = int(match.group(5) or 0)
        second = int(match.group(6) or 0)
        try:
            return datetime(year, month, day, hour, minute, second)
        except ValueError:
            return None
    return None


def _match_editor_keyword(values: list[str]) -> Optional[str]:
    """Return the first matching editing software keyword across metadata strings."""
    combined = " | ".join(v for v in values if v).lower()
    for kw in EDITING_SOFTWARE_KEYWORDS:
        if kw in combined:
            return kw
    return None


def _inspect_pdf_structure(path: Path) -> dict[str, Any]:
    """Inspect raw PDF bytes for %%EOF incremental saves and trailer /ID pairs."""
    raw = path.read_bytes()
    eof_count = raw.count(b"%%EOF")
    id_matches = PDF_TRAILER_ID_RE.findall(raw)

    trailer_id_missing = len(id_matches) == 0
    trailer_id_mismatch = False
    trailer_ids: list[tuple[str, str]] = []
    for first_id, second_id in id_matches:
        id1 = first_id.decode("ascii", errors="ignore").upper()
        id2 = second_id.decode("ascii", errors="ignore").upper()
        trailer_ids.append((id1, id2))
        if id1 != id2:
            trailer_id_mismatch = True

    return {
        "incremental_saves": max(1, eof_count) if eof_count > 0 else 0,
        "trailer_id_missing": trailer_id_missing,
        "trailer_id_mismatch": trailer_id_mismatch,
        "trailer_ids": trailer_ids,
    }


def check_metadata(file_path: str | Path) -> dict[str, Any]:
    """Inspect PDF metadata/structure or image EXIF/PNG chunks for tampering indicators."""
    path = Path(file_path)
    ext = path.suffix.lower()
    reasons: list[str] = []
    warnings: list[str] = []
    flagged_metadata: list[dict[str, Any]] = []

    has_editor_tag = False
    date_anomaly = False
    missing_metadata = False
    missing_metadata_count = 0
    trailer_id_mismatch = False
    trailer_id_missing = False
    incremental_saves = 1
    is_rasterized_pdf = False
    software_detected: Optional[str] = None
    creation_dt: Optional[datetime] = None
    modified_dt: Optional[datetime] = None
    raw_metadata: dict[str, Any] = {}

    if not path.is_file():
        return {
            "metadata_score": 0.0,
            "has_editor_tag": False,
            "date_anomaly": False,
            "missing_metadata": True,
            "missing_metadata_count": 4,
            "trailer_id_mismatch": False,
            "trailer_id_missing": False,
            "incremental_saves": 0,
            "is_rasterized_pdf": False,
            "software_detected": None,
            "creation_date": None,
            "modified_date": None,
            "raw_metadata": {},
            "flagged_metadata": [
                {
                    "field": "file",
                    "value": str(path),
                    "reason": "File not found on storage.",
                }
            ],
            "reasons": ["File not found on storage."],
            "warnings": ["File missing during metadata check."],
        }

    if ext == ".pdf":
        try:
            struct = _inspect_pdf_structure(path)
            incremental_saves = struct["incremental_saves"]
            trailer_id_mismatch = struct["trailer_id_mismatch"]
            trailer_id_missing = struct["trailer_id_missing"]

            if incremental_saves > 1:
                msg = f"PDF contains {incremental_saves} incremental saves (%%EOF markers > 1), indicating post-creation edits."
                reasons.append(msg)
                flagged_metadata.append(
                    {
                        "field": "incremental_saves",
                        "value": incremental_saves,
                        "reason": msg,
                    }
                )

            if trailer_id_mismatch:
                msg = "PDF trailer /ID mismatch (first ID != second ID), indicating the file was modified after creation."
                reasons.append(msg)
                flagged_metadata.append(
                    {
                        "field": "trailer_id",
                        "value": struct["trailer_ids"][-1] if struct["trailer_ids"] else "mismatch",
                        "reason": msg,
                    }
                )

            with pymupdf.open(str(path)) as pdf_doc:
                meta = pdf_doc.metadata or {}
                producer = str(meta.get("producer") or "").strip()
                creator = str(meta.get("creator") or "").strip()
                author = str(meta.get("author") or "").strip()
                raw_created = str(meta.get("creationDate") or "").strip()
                raw_modified = str(meta.get("modDate") or "").strip()

                raw_metadata = {
                    "format": meta.get("format") or "",
                    "producer": producer,
                    "creator": creator,
                    "author": author,
                    "creationDate": raw_created,
                    "modDate": raw_modified,
                    "incremental_saves": incremental_saves,
                    "trailer_id_mismatch": trailer_id_mismatch,
                    "trailer_id_missing": trailer_id_missing,
                }

                creation_dt = _parse_date(raw_created)
                modified_dt = _parse_date(raw_modified)

                # Check each metadata field individually for editing software fingerprints
                for field_name, field_val in (
                    ("producer", producer),
                    ("creator", creator),
                    ("author", author),
                ):
                    matched_kw = _match_editor_keyword([field_val])
                    if matched_kw:
                        has_editor_tag = True
                        if software_detected is None:
                            software_detected = field_val
                        msg = f"PDF {field_name} references editing or repacking software ({field_val})."
                        if msg not in reasons:
                            reasons.append(msg)
                        flagged_metadata.append(
                            {
                                "field": field_name,
                                "value": field_val,
                                "reason": f"Matches editing/repackaging software fingerprint '{matched_kw}'.",
                            }
                        )

                # Check missing core provenance fields
                missing_fields: list[str] = []
                if not producer:
                    missing_fields.append("producer")
                if not creator:
                    missing_fields.append("creator")
                if not raw_created:
                    missing_fields.append("creationDate")
                missing_metadata_count = len(missing_fields)

                if (not producer and not creator and not raw_created) or (
                    not creator and not raw_created
                ):
                    missing_metadata = True
                    msg = (
                        "PDF provenance metadata fields are stripped or missing "
                        f"({', '.join(missing_fields)})."
                    )
                    reasons.append(msg)
                    flagged_metadata.append(
                        {
                            "field": "missing_metadata",
                            "value": missing_fields,
                            "reason": msg,
                        }
                    )

                if trailer_id_missing and (missing_metadata or has_editor_tag):
                    msg = "PDF trailer /ID array is missing (commonly stripped when re-exporting via PDF manipulation tools)."
                    reasons.append(msg)
                    flagged_metadata.append(
                        {
                            "field": "trailer_id",
                            "value": "missing",
                            "reason": msg,
                        }
                    )

                # Check if PDF has embedded image(s) with zero selectable text (rasterized/flattened)
                total_text_chars = 0
                total_images = 0
                for page_idx in range(min(pdf_doc.page_count, 5)):
                    page = pdf_doc.load_page(page_idx)
                    total_text_chars += len(page.get_text("text").strip())
                    total_images += len(page.get_images(full=False))
                if total_images > 0 and total_text_chars == 0:
                    is_rasterized_pdf = True
                    msg = "PDF is image-only (0 selectable text characters with embedded raster image), consistent with screenshot/re-export tampering."
                    reasons.append(msg)
                    flagged_metadata.append(
                        {
                            "field": "pdf_text_layer",
                            "value": f"0 text chars, {total_images} image(s)",
                            "reason": msg,
                        }
                    )
        except Exception as exc:
            warnings.append(f"Could not parse PDF metadata ({exc}); treating metadata as missing.")
            missing_metadata = True
            missing_metadata_count = 3
    else:
        raw_values: list[tuple[str, str]] = []
        raw_created_str: Optional[str] = None
        raw_modified_str: Optional[str] = None

        try:
            with Image.open(str(path)) as img:
                info = dict(img.info or {})
                for key in (
                    "Software",
                    "software",
                    "Creator",
                    "creator",
                    "Producer",
                    "Comment",
                    "XML:com.adobe.xmp",
                ):
                    val = info.get(key)
                    if val:
                        raw_values.append((key, str(val)))
                if not raw_created_str and info.get("Creation Time"):
                    raw_created_str = str(info.get("Creation Time"))
                if not raw_modified_str and info.get("ModifyDate"):
                    raw_modified_str = str(info.get("ModifyDate"))

                exif = img.getexif()
                if exif:
                    sw = exif.get(305)
                    if sw:
                        raw_values.append(("EXIF:Software", str(sw)))
                    if exif.get(36867):
                        raw_created_str = raw_created_str or str(exif.get(36867))
                    elif exif.get(36868):
                        raw_created_str = raw_created_str or str(exif.get(36868))
                    if exif.get(306):
                        raw_modified_str = raw_modified_str or str(exif.get(306))
        except Exception as exc:
            warnings.append(f"Could not inspect image header with Pillow ({exc}).")

        if ext in {".jpg", ".jpeg", ".tif", ".tiff"}:
            try:
                with path.open("rb") as fh:
                    tags = exifread.process_file(fh, details=False)
                if tags:
                    for tag_name in ("Image Software", "Image ProcessingSoftware", "EXIF Software"):
                        if tag_name in tags:
                            raw_values.append((tag_name, str(tags[tag_name])))
                    if not raw_created_str and "EXIF DateTimeOriginal" in tags:
                        raw_created_str = str(tags["EXIF DateTimeOriginal"])
                    if not raw_modified_str and "Image DateTime" in tags:
                        raw_modified_str = str(tags["Image DateTime"])
            except Exception as exc:
                warnings.append(f"exifread failed ({exc}).")

        creation_dt = _parse_date(raw_created_str)
        modified_dt = _parse_date(raw_modified_str)
        raw_metadata = {
            "software_tags": [v for _, v in raw_values],
            "DateTimeOriginal": raw_created_str or "",
            "DateTime": raw_modified_str or "",
        }

        for field_name, field_val in raw_values:
            matched_kw = _match_editor_keyword([field_val])
            if matched_kw:
                has_editor_tag = True
                if software_detected is None:
                    software_detected = field_val
                msg = f"Image metadata references editing software ({field_val})."
                if msg not in reasons:
                    reasons.append(msg)
                flagged_metadata.append(
                    {
                        "field": field_name,
                        "value": field_val,
                        "reason": f"Matches editing software fingerprint '{matched_kw}'.",
                    }
                )

        if not raw_values and creation_dt is None and modified_dt is None:
            missing_metadata = True
            missing_metadata_count = 3
            msg = "Image EXIF/creation metadata is missing or stripped."
            reasons.append(msg)
            flagged_metadata.append(
                {
                    "field": "missing_metadata",
                    "value": True,
                    "reason": msg,
                }
            )

    if creation_dt and modified_dt:
        diff_seconds = (modified_dt - creation_dt).total_seconds()
        if diff_seconds > 60:
            date_anomaly = True
            msg = (
                f"Modified timestamp ({modified_dt.isoformat(timespec='seconds')}) "
                f"is later than creation timestamp ({creation_dt.isoformat(timespec='seconds')})."
            )
            reasons.append(msg)
            flagged_metadata.append(
                {
                    "field": "modDate > creationDate" if ext == ".pdf" else "DateTime > DateTimeOriginal",
                    "value": f"{modified_dt.isoformat(timespec='seconds')} > {creation_dt.isoformat(timespec='seconds')}",
                    "reason": msg,
                }
            )

    score = 0.0
    if has_editor_tag:
        score += 55.0
    if date_anomaly:
        score += 35.0
    if trailer_id_mismatch:
        score += 30.0
    if incremental_saves > 1:
        score += 25.0
    if is_rasterized_pdf:
        score += 30.0
    if missing_metadata:
        score += 20.0
    score = round(min(100.0, score), 2)

    return {
        "metadata_score": score,
        "has_editor_tag": has_editor_tag,
        "date_anomaly": date_anomaly,
        "missing_metadata": missing_metadata,
        "missing_metadata_count": missing_metadata_count,
        "trailer_id_mismatch": trailer_id_mismatch,
        "trailer_id_missing": trailer_id_missing,
        "incremental_saves": incremental_saves,
        "is_rasterized_pdf": is_rasterized_pdf,
        "software_detected": software_detected,
        "creation_date": creation_dt.isoformat() if creation_dt else None,
        "modified_date": modified_dt.isoformat() if modified_dt else None,
        "raw_metadata": raw_metadata,
        "flagged_metadata": flagged_metadata,
        "reasons": reasons,
        "warnings": warnings,
    }
