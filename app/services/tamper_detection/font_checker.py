"""PDF font-consistency forensics checker using PyMuPDF text span inspection."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pymupdf


def check_pdf_fonts(file_path: str | Path) -> dict[str, Any]:
    """Inspect PDF text spans to detect spliced or overwritten fields with mismatched fonts."""
    path = Path(file_path)
    if path.suffix.lower() != ".pdf" or not path.is_file():
        return {
            "font_anomaly_score": 0.0,
            "font_count": 0,
            "fonts_seen": [],
            "anomalous_snippets": [],
            "reasons": [],
            "warnings": [],
        }

    warnings: list[str] = []
    reasons: list[str] = []
    anomalous_snippets: list[dict[str, Any]] = []
    fonts_counter: Counter[str] = Counter()
    line_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

    try:
        with pymupdf.open(str(path)) as doc:
            for page_idx in range(doc.page_count):
                page = doc.load_page(page_idx)
                text_dict = page.get_text("dict")
                for block in text_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        line_bbox = line.get("bbox", (0, 0, 0, 0))
                        for span in line.get("spans", []):
                            text = str(span.get("text") or "").strip()
                            if not text:
                                continue
                            origin = span.get("origin") or (0.0, line_bbox[1])
                            y_coord = float(origin[1])
                            y_bucket = round(y_coord / 5.0) * 5
                            font_name = str(span.get("font") or "Unknown")
                            font_base = font_name.split("+")[-1]
                            size = round(float(span.get("size") or 0.0), 1)
                            color = int(span.get("color") or 0)
                            fonts_counter[font_base] += len(text)
                            line_groups[(page_idx, y_bucket)].append(
                                {
                                    "text": text,
                                    "font": font_base,
                                    "size": size,
                                    "color": color,
                                    "page": page_idx + 1,
                                }
                            )
    except Exception as exc:
        warnings.append(f"Could not parse PDF font spans ({exc}).")
        return {
            "font_anomaly_score": 0.0,
            "font_count": 0,
            "fonts_seen": [],
            "anomalous_snippets": [],
            "reasons": [],
            "warnings": warnings,
        }

    if not fonts_counter:
        return {
            "font_anomaly_score": 0.0,
            "font_count": 0,
            "fonts_seen": [],
            "anomalous_snippets": [],
            "reasons": [],
            "warnings": warnings,
        }

    dominant_font = fonts_counter.most_common(1)[0][0]
    mixed_line_count = 0
    size_outlier_count = 0

    for (_page_idx, _y), spans in line_groups.items():
        if len(spans) < 2:
            continue
        line_fonts = {s["font"] for s in spans}
        line_sizes = {s["size"] for s in spans}
        if len(line_fonts) > 1:
            mixed_line_count += 1
            anomalous_snippets.append(
                {
                    "page": spans[0]["page"],
                    "line_text": " ".join(s["text"] for s in spans)[:120],
                    "fonts": sorted(line_fonts),
                    "sizes": sorted(line_sizes),
                    "issue": "Mixed font families on the same line",
                }
            )
        elif line_sizes and (max(line_sizes) - min(line_sizes)) >= 2.5:
            size_outlier_count += 1
            anomalous_snippets.append(
                {
                    "page": spans[0]["page"],
                    "line_text": " ".join(s["text"] for s in spans)[:120],
                    "fonts": sorted(line_fonts),
                    "sizes": sorted(line_sizes),
                    "issue": "Font size jump within the same line",
                }
            )

    distinct_fonts = len(fonts_counter)
    score = 0.0
    if mixed_line_count > 0:
        score += min(65.0, mixed_line_count * 35.0)
        reasons.append(
            f"PDF contains {mixed_line_count} line(s) with mixed font families "
            f"(dominant font: {dominant_font})."
        )
    if size_outlier_count > 0:
        score += min(25.0, size_outlier_count * 15.0)
        reasons.append(
            f"PDF contains {size_outlier_count} line(s) with abrupt font size changes."
        )
    if distinct_fonts >= 4:
        score += min(25.0, (distinct_fonts - 3) * 12.5)
        reasons.append(
            f"PDF uses {distinct_fonts} distinct font families ({', '.join(sorted(fonts_counter))})."
        )

    return {
        "font_anomaly_score": round(min(100.0, score), 2),
        "font_count": distinct_fonts,
        "fonts_seen": sorted(fonts_counter.keys()),
        "anomalous_snippets": anomalous_snippets[:10],
        "reasons": reasons,
        "warnings": warnings,
    }
