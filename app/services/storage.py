"""Safe document validation and UUID-based local file storage."""

from dataclasses import dataclass
from pathlib import Path
import uuid
from fastapi import UploadFile

from app.config import settings

ALLOWED_EXTENSIONS_BY_MIME: dict[str, set[str]] = {
    "image/jpeg": {".jpg", ".jpeg"},
    "image/png": {".png"},
    "application/pdf": {".pdf"},
}
ALLOWED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".pdf"}


class FileValidationError(ValueError):
    """Raised when an uploaded file fails type, extension, or size validation."""


@dataclass(frozen=True)
class StoredFile:
    """Metadata returned after safely saving an uploaded file."""

    original_filename: str
    stored_path: str
    content_type: str
    size_bytes: int


def _sanitize_original_filename(filename: str | None) -> str:
    """Extract safe display filename without directory components."""
    raw = (filename or "document").strip()
    return Path(raw).name or "document"


async def validate_upload_file(upload: UploadFile, label: str = "Document") -> tuple[str, str, bytes]:
    """Validate extension, MIME content type, and size, returning safe name, mime, and bytes."""
    original_name = _sanitize_original_filename(upload.filename)
    ext = Path(original_name).suffix.lower()
    content_type = (upload.content_type or "").split(";")[0].strip().lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(
            f"{label}: unsupported file extension '{ext or 'none'}'. Allowed types: JPG, JPEG, PNG, PDF."
        )

    allowed_exts_for_mime = ALLOWED_EXTENSIONS_BY_MIME.get(content_type)
    if not allowed_exts_for_mime or ext not in allowed_exts_for_mime:
        raise FileValidationError(
            f"{label}: invalid content type '{content_type or 'unknown'}' for '{ext}' file. "
            "Allowed types: JPG, JPEG, PNG, PDF."
        )

    max_bytes = settings.max_upload_bytes
    content = await upload.read(max_bytes + 1)
    if len(content) == 0:
        raise FileValidationError(f"{label}: uploaded file is empty.")
    if len(content) > max_bytes:
        raise FileValidationError(
            f"{label}: file exceeds maximum allowed size of {settings.max_upload_mb} MB."
        )

    return original_name, content_type, content


def save_validated_bytes(
    application_id: int,
    original_name: str,
    content_type: str,
    content: bytes,
    upload_root: Path | None = None,
) -> StoredFile:
    """Persist validated file bytes under uploads/<application_id>/<uuid><ext>."""
    base_dir = (upload_root or settings.upload_dir).resolve()
    app_dir = (base_dir / str(application_id)).resolve()
    if app_dir.parent != base_dir:
        raise FileValidationError("Invalid application storage path.")

    app_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(original_name).suffix.lower()
    random_name = f"{uuid.uuid4().hex}{ext}"
    target_path = (app_dir / random_name).resolve()
    target_path.write_bytes(content)

    # Store relative path under upload root when possible for portability
    try:
        stored_rel = str(target_path.relative_to(base_dir))
    except ValueError:
        stored_rel = str(target_path)

    return StoredFile(
        original_filename=original_name,
        stored_path=stored_rel,
        content_type=content_type,
        size_bytes=len(content),
    )


def resolve_stored_path(stored_path: str, upload_root: Path | None = None) -> Path:
    """Safely resolve a stored document path inside the configured upload root."""
    base_dir = (upload_root or settings.upload_dir).resolve()
    candidate = Path(stored_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()
    if base_dir not in resolved.parents:
        raise FileValidationError("Invalid document storage location.")
    return resolved
