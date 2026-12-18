"""Generate a labeled synthetic dataset of genuine and tampered loan documents (PNG & PDF).

Produces salary slips, bank statements, and ID proofs under `data/synthetic_docs/`
with a `manifest.csv` recording ground-truth labels and applicant-declared fields.
"""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path
import random
import sys

import pymupdf
from PIL import Image, ImageDraw, PngImagePlugin

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_OUT_DIR = ROOT_DIR / "data" / "synthetic_docs"

SAMPLE_NAMES = [
    "Ananya Rao",
    "Rohan Verma",
    "Meera Nair",
    "Karthik Reddy",
    "Sneha Iyer",
    "Vikram Joshi",
    "Priya Menon",
    "Arjun Kulkarni",
]
EDITORS = [
    "Adobe Photoshop 2025",
    "Canva Pro Export",
    "GIMP 2.10.36",
    "PDFEscape Editor",
    "Adobe Illustrator CC",
]


def _render_doc_lines(doc_type: str, name: str, dob: str, salary: int, pan: str) -> list[tuple[str, str]]:
    """Build structured label/value pairs for synthetic loan documents."""
    if doc_type == "salary_slip":
        return [
            ("CREDVERIFY PAYROLL STATEMENT", ""),
            ("Employee Name:", name),
            ("DOB:", dob),
            ("PAN:", pan),
            ("Gross Salary:", f"INR {int(salary * 1.15):,}"),
            ("Net Salary:", f"INR {salary:,}"),
        ]
    if doc_type == "bank_statement":
        return [
            ("NATIONAL TRUST BANK STATEMENT", ""),
            ("Account Holder:", name),
            ("DOB:", dob),
            ("PAN:", pan),
            ("Monthly Income:", f"INR {salary:,}"),
            ("Closing Balance:", f"INR {salary * 3:,}"),
        ]
    return [
        ("GOVERNMENT IDENTITY CARD", ""),
        ("Full Name:", name),
        ("DOB:", dob),
        ("PAN:", pan),
        ("Verified Income:", f"INR {salary:,}"),
    ]


def _create_pdf_doc(
    out_path: Path,
    *,
    doc_type: str,
    name: str,
    dob: str,
    salary: int,
    pan: str,
    tampered: bool,
    rng: random.Random,
) -> None:
    """Create a genuine or tampered PDF document using PyMuPDF."""
    lines = _render_doc_lines(doc_type, name, dob, salary, pan)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=420)

    y = 55
    for idx, (label, val) in enumerate(lines):
        if idx == 0:
            page.insert_text((50, y), label, fontname="helv", fontsize=15)
            y += 38
            continue

        page.insert_text((50, y), label, fontname="helv", fontsize=11)
        val_font = "helv"
        val_size = 11.0
        if tampered and idx in (4, 5) and rng.random() < 0.70:
            # Simulate spliced/overwritten field in a mismatched font & size
            val_font = rng.choice(["cour", "tiro"])
            val_size = rng.choice([10.0, 13.5, 14.0])
            page.draw_rect(pymupdf.Rect(215, y - 12, 420, y + 4), color=(1, 1, 1), fill=(0.98, 0.98, 0.98))
        page.insert_text((220, y), val, fontname=val_font, fontsize=val_size)
        y += 28

    if tampered:
        if rng.random() < 0.25:
            # Tampered PDF with metadata stripped/cleaned (relies on font/OCR/ELA)
            doc.set_metadata({})
        else:
            editor = rng.choice(EDITORS)
            created = "D:20260110093000+00'00'"
            modified = "D:20260118164500+00'00'" if rng.random() < 0.75 else created
            doc.set_metadata(
                {
                    "producer": editor,
                    "creator": editor,
                    "creationDate": created,
                    "modDate": modified,
                }
            )
    else:
        if rng.random() < 0.12:
            # Hard-negative genuine PDF: exported from browser/portal with stripped metadata
            doc.set_metadata({})
        else:
            ts = "D:20260110093000+00'00'"
            doc.set_metadata(
                {
                    "producer": "CredVerify Report Engine 1.0",
                    "creator": "CredVerify HR Portal",
                    "creationDate": ts,
                    "modDate": ts,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    doc.close()


def _create_image_doc(
    out_path: Path,
    *,
    doc_type: str,
    name: str,
    dob: str,
    salary: int,
    pan: str,
    tampered: bool,
    rng: random.Random,
) -> None:
    """Create a genuine or tampered PNG/JPEG document with realistic EXIF & ELA traits."""
    lines = _render_doc_lines(doc_type, name, dob, salary, pan)
    img = Image.new("RGB", (760, 460), color=(246, 248, 250))
    draw = ImageDraw.Draw(img)

    # Light background grid/border like a real scanned statement
    draw.rectangle([(20, 20), (740, 440)], outline=(180, 190, 200), width=2)
    y = 48
    for idx, (label, val) in enumerate(lines):
        if idx == 0:
            draw.text((44, y), label, fill=(25, 40, 75))
            y += 45
            continue
        draw.text((44, y), label, fill=(55, 65, 80))
        draw.text((280, y), val, fill=(15, 23, 42))
        y += 38

    # Simulate initial scan/JPEG baseline compression so genuine images have uniform ELA
    base_buf = BytesIO()
    img.save(base_buf, format="JPEG", quality=72 if tampered else 90)
    base_buf.seek(0)
    with Image.open(base_buf) as reloaded:
        final_img = reloaded.convert("RGB")

    if tampered:
        # Splice high-contrast altered region at uncompressed quality (triggers ELA spike)
        splice = Image.new("RGB", (260, 48), color=(255, 255, 255))
        sdraw = ImageDraw.Draw(splice)
        sdraw.rectangle([(0, 0), (259, 47)], outline=(20, 20, 20), width=1)
        sdraw.text((10, 14), f"INR {salary:,} [VERIFIED]", fill=(0, 0, 0))
        final_img.paste(splice, (275, 195))

        png_info = PngImagePlugin.PngInfo()
        if rng.random() < 0.85:
            editor = rng.choice(EDITORS)
            png_info.add_text("Software", editor)
            png_info.add_text("Creation Time", "2026-01-10T09:00:00")
            png_info.add_text("ModifyDate", "2026-01-16T15:30:00")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        final_img.save(str(out_path), format="PNG", pnginfo=png_info)
    else:
        png_info = PngImagePlugin.PngInfo()
        png_info.add_text("Software", "Epson Document Scanner v4.2")
        png_info.add_text("Creation Time", "2026-01-10T09:00:00")
        png_info.add_text("ModifyDate", "2026-01-10T09:00:00")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        final_img.save(str(out_path), format="PNG", pnginfo=png_info)


def generate_synthetic_dataset(
    output_dir: Path = DEFAULT_OUT_DIR,
    *,
    count_per_class: int = 120,
    seed: int = 42,
) -> Path:
    """Generate genuine & tampered synthetic PDFs/PNGs and write `manifest.csv`."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"

    doc_types = ("salary_slip", "bank_statement", "id_proof")
    rows: list[dict[str, str | int | float]] = []

    for label in (0, 1):
        folder_name = "tampered" if label == 1 else "genuine"
        for i in range(count_per_class):
            doc_type = doc_types[i % len(doc_types)]
            ext = "pdf" if i % 2 == 0 else "png"
            declared_name = SAMPLE_NAMES[i % len(SAMPLE_NAMES)]
            declared_income = rng.choice([35000, 48000, 65000, 85000, 110000, 145000])
            declared_dob = f"199{i % 9}-0{(i % 8) + 1}-1{(i % 9)}"
            pan = f"ABCDE{1000 + i:04d}F"

            doc_name = declared_name
            doc_income = declared_income
            if label == 1 and rng.random() < 0.7:
                # Inflate salary in document compared to declared amount (or alter name)
                doc_income = int(declared_income * rng.uniform(1.45, 2.3))
                if rng.random() < 0.25:
                    doc_name = "Unknown Holder"

            rel_path = Path(folder_name) / f"{doc_type}_{i:03d}.{ext}"
            full_path = output_dir / rel_path

            if ext == "pdf":
                _create_pdf_doc(
                    full_path,
                    doc_type=doc_type,
                    name=doc_name,
                    dob=declared_dob,
                    salary=doc_income,
                    pan=pan,
                    tampered=bool(label),
                    rng=rng,
                )
            else:
                _create_image_doc(
                    full_path,
                    doc_type=doc_type,
                    name=doc_name,
                    dob=declared_dob,
                    salary=doc_income,
                    pan=pan,
                    tampered=bool(label),
                    rng=rng,
                )

            rows.append(
                {
                    "file_path": str(full_path),
                    "doc_type": doc_type,
                    "label": label,
                    "declared_name": declared_name,
                    "declared_income": declared_income,
                    "declared_dob": declared_dob,
                }
            )

    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "file_path",
                "doc_type",
                "label",
                "declared_name",
                "declared_income",
                "declared_dob",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} synthetic documents at {output_dir}")
    return manifest_path


if __name__ == "__main__":
    generate_synthetic_dataset()
