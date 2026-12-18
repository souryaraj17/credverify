"""Prepare tabular tamper feature dataset from Find it Again! and synthetic documents.

Outputs `data/processed/tamper_features.csv` with columns:
  source, doc_type, metadata_score, has_editor_tag, date_anomaly,
  ela_mean, ela_std, ela_max, ela_high_diff_ratio,
  font_anomaly_score, ocr_mismatch_score, label
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.tamper_detection.ela_analyzer import run_ela  # noqa: E402
from app.services.tamper_detection.font_checker import check_pdf_fonts  # noqa: E402
from app.services.tamper_detection.metadata_checker import check_metadata  # noqa: E402
from app.services.tamper_detection.ocr_checker import check_ocr_consistency  # noqa: E402
from scripts.generate_synthetic_docs import (  # noqa: E402
    DEFAULT_OUT_DIR as SYNTHETIC_DIR,
    generate_synthetic_dataset,
)

FIND_IT_AGAIN_DIRS = (
    ROOT_DIR / "data" / "find_it_again",
    ROOT_DIR / "data" / "findit2",
)
PROCESSED_CSV = ROOT_DIR / "data" / "processed" / "tamper_features.csv"

CSV_COLUMNS = [
    "source",
    "doc_type",
    "metadata_score",
    "has_editor_tag",
    "date_anomaly",
    "ela_mean",
    "ela_std",
    "ela_max",
    "ela_high_diff_ratio",
    "font_anomaly_score",
    "ocr_mismatch_score",
    "label",
]


def load_find_it_again_records(base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load labeled records from `data/find_it_again/` or `data/findit2/` if present.

    Supports:
      - Official Find it Again! (`findit2`) layout: `train.txt`, `val.txt`, `test.txt`
        CSV files with `image` and `forged` columns pointing into `train/`, `val/`, `test/`.
      - Custom `labels.csv` with (`filename` or `file_path`, `label` in {0,1}).
      - `genuine/` and `tampered/` subdirectories containing image/PDF files.
    """
    candidates = [base_dir] if base_dir is not None else list(FIND_IT_AGAIN_DIRS)
    resolved_dir = next((d for d in candidates if d is not None and d.exists()), None)
    if resolved_dir is None:
        print(
            f"[Info] Find it Again! dataset not found in {[str(c) for c in candidates]}. "
            "Proceeding with synthetic documents (see README for Find it Again! layout)."
        )
        return []

    records: list[dict[str, Any]] = []

    # 1. Official Find it Again! (`findit2`) split files: train.txt, val.txt, test.txt
    split_files_found = False
    for split_name in ("train", "val", "test"):
        split_csv = resolved_dir / f"{split_name}.txt"
        split_dir = resolved_dir / split_name
        if not split_csv.is_file():
            continue
        split_files_found = True
        with split_csv.open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                img_name = (row.get("image") or row.get("filename") or "").strip()
                raw_label = row.get("forged") if "forged" in row else row.get("label")
                if not img_name or raw_label is None or str(raw_label).strip() == "":
                    continue
                img_path = split_dir / img_name
                if not img_path.is_file():
                    img_path = resolved_dir / img_name
                if img_path.is_file():
                    records.append(
                        {
                            "source": "find_it_again",
                            "file_path": str(img_path),
                            "doc_type": "receipt",
                            "label": int(float(str(raw_label).strip())),
                            "applicant_data": None,
                        }
                    )
    if split_files_found and records:
        pos = sum(r["label"] for r in records)
        print(
            f"Loaded {len(records)} Find it Again! records from {resolved_dir} "
            f"({pos} forged, {len(records) - pos} genuine)."
        )
        return records

    # 2. Custom labels.csv layout
    labels_csv = resolved_dir / "labels.csv"
    if labels_csv.is_file():
        with labels_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                raw_path = row.get("file_path") or row.get("filename") or ""
                if not raw_path:
                    continue
                img_path = Path(raw_path)
                if not img_path.is_absolute():
                    img_path = resolved_dir / img_path
                if img_path.is_file():
                    records.append(
                        {
                            "source": "find_it_again",
                            "file_path": str(img_path),
                            "doc_type": row.get("doc_type") or "receipt",
                            "label": int(row["label"]),
                            "applicant_data": None,
                        }
                    )
        print(f"Loaded {len(records)} Find it Again! records from {labels_csv}.")
        return records

    # 3. Folder-per-class layout (genuine/ & tampered/)
    for sub_name, label in (("genuine", 0), ("tampered", 1)):
        sub_dir = resolved_dir / sub_name
        if sub_dir.is_dir():
            for p in sorted(sub_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
                    records.append(
                        {
                            "source": "find_it_again",
                            "file_path": str(p),
                            "doc_type": "receipt",
                            "label": label,
                            "applicant_data": None,
                        }
                    )

    if not records:
        print(
            f"[Info] No Find it Again! labeled files detected under {resolved_dir}; "
            "proceeding with synthetic dataset."
        )
    else:
        print(f"Loaded {len(records)} Find it Again! records from {resolved_dir}.")
    return records


def load_synthetic_records(manifest_path: Path = SYNTHETIC_DIR / "manifest.csv") -> list[dict[str, Any]]:
    """Load synthetic manifest, generating synthetic docs first if missing."""
    if not manifest_path.is_file():
        manifest_path = generate_synthetic_dataset(manifest_path.parent)

    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            records.append(
                {
                    "source": "synthetic",
                    "file_path": row["file_path"],
                    "doc_type": row["doc_type"],
                    "label": int(row["label"]),
                    "applicant_data": {
                        "full_name": row["declared_name"],
                        "monthly_income": float(row["declared_income"]),
                        "dob": row["declared_dob"],
                    },
                }
            )
    return records


def extract_features_to_csv(output_csv: Path = PROCESSED_CSV) -> Path:
    """Extract forensic features for all available documents and write CSV."""
    records = load_find_it_again_records() + load_synthetic_records()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    feature_rows: list[dict[str, Any]] = []
    total = len(records)
    for idx, rec in enumerate(records, start=1):
        fpath = Path(rec["file_path"])
        meta = check_metadata(fpath)
        ela = run_ela(fpath, save_heatmap=False)
        fonts = check_pdf_fonts(fpath)
        ocr = check_ocr_consistency(fpath, applicant_data=rec["applicant_data"])

        feature_rows.append(
            {
                "source": rec["source"],
                "doc_type": rec["doc_type"],
                "metadata_score": meta["metadata_score"],
                "has_editor_tag": int(bool(meta["has_editor_tag"])),
                "date_anomaly": int(bool(meta["date_anomaly"])),
                "ela_mean": ela["ela_mean"],
                "ela_std": ela["ela_std"],
                "ela_max": ela["ela_max"],
                "ela_high_diff_ratio": ela["ela_high_diff_ratio"],
                "font_anomaly_score": fonts["font_anomaly_score"],
                "ocr_mismatch_score": ocr["ocr_mismatch_score"],
                "label": int(rec["label"]),
            }
        )
        if idx % 100 == 0 or idx == total:
            print(f"Processed {idx}/{total} documents...", flush=True)

    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(feature_rows)

    print(f"Saved {len(feature_rows)} extracted feature rows to {output_csv}")
    return output_csv


if __name__ == "__main__":
    extract_features_to_csv()
