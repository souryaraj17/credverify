"""Metadata and EXIF forensics checker for uploaded PDF and image loan documents."""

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
    "gimp",
    "canva",
    "illustrator",
    "adobe illustrator",
    "pdfescape",
    "sejda",
    "smallpdf",
    "ilovepdf",
    "foxit phantompdf",
    "nitro",
    "inkscape",
    "coreldraw",
    "affinity",
    "pixlr",
    "snapseed",
    "lightroom",
    "paint.net",
)

PDF_DATE_RE = re.compile(
    r"^(?:D:)?(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?"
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


def check_metadata(file_path: str | Path) -> dict[str, Any]:
    """Inspect PDF metadata or image EXIF/PNG info chunks for tampering indicators."""
    path = Path(file_path)
    ext = path.suffix.lower()
    reasons: list[str] = []
    warnings: list[str] = []

    has_editor_tag = False
    date_anomaly = False
    missing_metadata = False
    software_detected: Optional[str] = None
    creation_dt: Optional[datetime] = None
    modified_dt: Optional[datetime] = None

    if not path.is_file():
        return {
            "metadata_score": 0.0,
            "has_editor_tag": False,
            "date_anomaly": False,
            "missing_metadata": True,
            "software_detected": None,
            "creation_date": None,
            "modified_date": None,
            "reasons": ["File not found on storage."],
            "warnings": ["File missing during metadata check."],
        }

    if ext == ".pdf":
        try:
            with pymupdf.open(str(path)) as pdf_doc:
                meta = pdf_doc.metadata or {}
                producer = str(meta.get("producer") or "").strip()
                creator = str(meta.get("creator") or "").strip()
                author = str(meta.get("author") or "").strip()
                raw_created = str(meta.get("creationDate") or "").strip()
                raw_modified = str(meta.get("modDate") or "").strip()

                creation_dt = _parse_date(raw_created)
                modified_dt = _parse_date(raw_modified)

                matched = _match_editor_keyword([producer, creator, author])
                if matched:
                    has_editor_tag = True
                    software_detected = producer or creator or matched
                    reasons.append(
                        f"PDF metadata references editing software ({software_detected})."
                    )

                if not producer and not creator and not raw_created:
                    missing_metadata = True
                    reasons.append("PDF metadata fields (Producer/Creator/CreationDate) are stripped or missing.")
        except Exception as exc:
            warnings.append(f"Could not parse PDF metadata ({exc}); treating metadata as missing.")
            missing_metadata = True
    else:
        raw_values: list[str] = []
        raw_created_str: Optional[str] = None
        raw_modified_str: Optional[str] = None

        try:
            with Image.open(str(path)) as img:
                info = dict(img.info or {})
                for key in ("Software", "software", "Creator", "creator", "Producer", "Comment", "XML:com.adobe.xmp"):
                    val = info.get(key)
                    if val:
                        raw_values.append(str(val))
                if not raw_created_str and info.get("Creation Time"):
                    raw_created_str = str(info.get("Creation Time"))
                if not raw_modified_str and info.get("ModifyDate"):
                    raw_modified_str = str(info.get("ModifyDate"))

                exif = img.getexif()
                if exif:
                    # 305=Software, 306=DateTime, 36867=DateTimeOriginal, 36868=DateTimeDigitized
                    sw = exif.get(305)
                    if sw:
                        raw_values.append(str(sw))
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
                            raw_values.append(str(tags[tag_name]))
                    if not raw_created_str and "EXIF DateTimeOriginal" in tags:
                        raw_created_str = str(tags["EXIF DateTimeOriginal"])
                    if not raw_modified_str and "Image DateTime" in tags:
                        raw_modified_str = str(tags["Image DateTime"])
            except Exception as exc:
                warnings.append(f"exifread failed ({exc}).")

        creation_dt = _parse_date(raw_created_str)
        modified_dt = _parse_date(raw_modified_str)

        matched = _match_editor_keyword(raw_values)
        if matched:
            has_editor_tag = True
            software_detected = raw_values[0] if raw_values else matched
            reasons.append(
                f"Image metadata references editing software ({software_detected})."
            )

        if not raw_values and creation_dt is None and modified_dt is None:
            missing_metadata = True
            reasons.append("Image EXIF/creation metadata is missing or stripped.")

    if creation_dt and modified_dt:
        diff_seconds = (modified_dt - creation_dt).total_seconds()
        if diff_seconds > 60:
            date_anomaly = True
            reasons.append(
                f"Modified timestamp ({modified_dt.isoformat(timespec='seconds')}) "
                f"is later than creation timestamp ({creation_dt.isoformat(timespec='seconds')})."
            )

    score = 0.0
    if has_editor_tag:
        score += 55.0
    if date_anomaly:
        score += 35.0
    if missing_metadata:
        score += 15.0
    score = round(min(100.0, score), 2)

    return {
        "metadata_score": score,
        "has_editor_tag": has_editor_tag,
        "date_anomaly": date_anomaly,
        "missing_metadata": missing_metadata,
        "software_detected": software_detected,
        "creation_date": creation_dt.isoformat() if creation_dt else None,
        "modified_date": modified_dt.isoformat() if modified_dt else None,
        "reasons": reasons,
        "warnings": warnings,
    }
