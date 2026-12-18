"""Error Level Analysis (ELA) visual forensics analyzer for images and PDFs."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image
import pymupdf


def _load_rgb_image(file_path: Path) -> tuple[Optional[Image.Image], list[str]]:
    """Load an image or rasterize the first page of a PDF to an RGB PIL Image."""
    warnings: list[str] = []
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        try:
            with pymupdf.open(str(file_path)) as doc:
                if doc.page_count == 0:
                    return None, ["PDF has zero pages; ELA skipped."]
                page = doc.load_page(0)
                pix = page.get_pixmap(dpi=150, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                return img, warnings
        except Exception as exc:
            warnings.append(f"Could not rasterize PDF for ELA ({exc}).")
            return None, warnings

    try:
        with Image.open(str(file_path)) as opened:
            return opened.convert("RGB"), warnings
    except Exception as exc:
        warnings.append(f"Could not open image for ELA ({exc}).")
        return None, warnings


def run_ela(
    file_path: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
    quality: int = 90,
    save_heatmap: bool = True,
) -> dict[str, Any]:
    """Run Error Level Analysis (JPEG quality=90 re-compression) and save a heatmap PNG."""
    path = Path(file_path)
    reasons: list[str] = []
    img, warnings = _load_rgb_image(path)

    if img is None:
        return {
            "ela_mean": 0.0,
            "ela_std": 0.0,
            "ela_max": 0.0,
            "ela_high_diff_ratio": 0.0,
            "ela_score": 0.0,
            "ela_image_path": None,
            "reasons": reasons,
            "warnings": warnings,
        }

    # Re-save as JPEG at configured quality in memory
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as recomp:
        recomp_rgb = recomp.convert("RGB")

    orig_arr = np.asarray(img, dtype=np.float32)
    recomp_arr = np.asarray(recomp_rgb, dtype=np.float32)

    diff_rgb = np.abs(orig_arr - recomp_arr)
    diff_gray = diff_rgb.mean(axis=2)

    ela_mean = float(np.mean(diff_gray))
    ela_std = float(np.std(diff_gray))
    ela_max = float(np.max(diff_gray))

    # Threshold capturing localized high-error regions compared to global baseline
    high_thresh = max(12.0, ela_mean + 3.0 * ela_std)
    high_mask = diff_gray >= high_thresh
    ela_high_diff_ratio = float(np.mean(high_mask))

    # Heuristic 0-100 score emphasizing localized variance spikes (spliced text/blocks)
    std_component = min(45.0, max(0.0, (ela_std - 2.0) * 6.0))
    max_component = min(30.0, max(0.0, (ela_max - 15.0) * 0.6))
    ratio_component = min(25.0, ela_high_diff_ratio * 2500.0)
    ela_score = round(min(100.0, std_component + max_component + ratio_component), 2)

    if ela_score >= 45.0:
        reasons.append(
            f"ELA detected localized compression variance "
            f"(std={ela_std:.2f}, max={ela_max:.1f}, outlier_ratio={ela_high_diff_ratio:.4f})."
        )

    ela_image_path: Optional[str] = None
    if save_heatmap:
        target_dir = Path(output_dir) if output_dir else path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        heatmap_path = target_dir / f"{path.stem}_ela.png"

        # Amplify differences cleanly for officer visual inspection
        scale = 255.0 / max(ela_max, 12.0)
        norm_u8 = np.clip(diff_gray * scale, 0, 255).astype(np.uint8)
        colored_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(heatmap_path), colored_bgr)
        ela_image_path = str(heatmap_path)

    return {
        "ela_mean": round(ela_mean, 4),
        "ela_std": round(ela_std, 4),
        "ela_max": round(ela_max, 4),
        "ela_high_diff_ratio": round(ela_high_diff_ratio, 6),
        "ela_score": ela_score,
        "ela_image_path": ela_image_path,
        "reasons": reasons,
        "warnings": warnings,
    }
