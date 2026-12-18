"""PDF font, size, and color consistency forensics checker using PyMuPDF."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pymupdf


def _format_hex_color(color_int: int) -> str:
    """Format PyMuPDF integer RGB color as #RRGGBB."""
    return f"#{color_int & 0xFFFFFF:06X}"


def check_pdf_fonts(file_path: str | Path) -> dict[str, Any]:
    """Inspect PDF text spans to detect spliced or overwritten fields and flag edited credentials."""
    path = Path(file_path)
    if path.suffix.lower() != ".pdf" or not path.is_file():
        return {
            "font_anomaly_score": 0.0,
            "font_count": 0,
            "fonts_seen": [],
            "anomalous_snippets": [],
            "flagged_credentials": [],
            "reasons": [],
            "warnings": [],
        }

    warnings: list[str] = []
    reasons: list[str] = []
    anomalous_snippets: list[dict[str, Any]] = []
    flagged_credentials: list[dict[str, Any]] = []
    fonts_counter: Counter[str] = Counter()
    sizes_counter: Counter[float] = Counter()
    colors_counter: Counter[int] = Counter()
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

                            weight = len(text)
                            fonts_counter[font_base] += weight
                            sizes_counter[size] += weight
                            colors_counter[color] += weight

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
            "flagged_credentials": [],
            "reasons": [],
            "warnings": warnings,
        }

    if not fonts_counter:
        return {
            "font_anomaly_score": 0.0,
            "font_count": 0,
            "fonts_seen": [],
            "anomalous_snippets": [],
            "flagged_credentials": [],
            "reasons": [],
            "warnings": warnings,
        }

    dominant_font = fonts_counter.most_common(1)[0][0]
    dominant_size = sizes_counter.most_common(1)[0][0]
    dominant_color = colors_counter.most_common(1)[0][0]

    mixed_line_count = 0
    size_outlier_count = 0
    color_outlier_count = 0

    for (_page_idx, _y), spans in line_groups.items():
        # Filter out pure symbol/punctuation fallback spans (e.g., currency glyphs like '₹' rendered via fallback font)
        alnum_spans = [s for s in spans if any(ch.isalnum() for ch in s["text"])]
        if len(alnum_spans) < 2:
            continue

        line_text = " ".join(s["text"] for s in spans)[:140]
        line_fonts = {s["font"] for s in alnum_spans}
        line_sizes = {s["size"] for s in alnum_spans}
        line_colors = {s["color"] for s in alnum_spans}

        # Ignore benign Regular/Bold pairs of the exact same font family on table headers/totals
        base_families = {f.split("-")[0] for f in line_fonts}

        if len(base_families) > 1:
            mixed_line_count += 1
            anomalous_snippets.append(
                {
                    "page": alnum_spans[0]["page"],
                    "line_text": line_text,
                    "fonts": sorted(line_fonts),
                    "sizes": sorted(line_sizes),
                    "issue": "Mixed font families on the same line",
                }
            )
            for s in alnum_spans:
                if s["font"].split("-")[0] != dominant_font.split("-")[0]:
                    flagged_credentials.append(
                        {
                            "field_text": s["text"],
                            "context_line": line_text,
                            "page": s["page"],
                            "reason": (
                                f"Font family '{s['font']}' ({s['size']}pt) deviates from "
                                f"dominant document style '{dominant_font}' ({dominant_size}pt)."
                            ),
                        }
                    )
        elif line_sizes and (max(line_sizes) - min(line_sizes)) >= 2.5:
            size_outlier_count += 1
            anomalous_snippets.append(
                {
                    "page": alnum_spans[0]["page"],
                    "line_text": line_text,
                    "fonts": sorted(line_fonts),
                    "sizes": sorted(line_sizes),
                    "issue": "Font size jump within the same line",
                }
            )
            for s in alnum_spans:
                if abs(s["size"] - dominant_size) >= 2.5:
                    flagged_credentials.append(
                        {
                            "field_text": s["text"],
                            "context_line": line_text,
                            "page": s["page"],
                            "reason": (
                                f"Font size {s['size']}pt deviates from dominant line/body size {dominant_size}pt."
                            ),
                        }
                    )

        if len(line_colors) > 1:
            color_outlier_count += 1
            for s in alnum_spans:
                if s["color"] != dominant_color:
                    flagged_credentials.append(
                        {
                            "field_text": s["text"],
                            "context_line": line_text,
                            "page": s["page"],
                            "reason": (
                                f"Text color {_format_hex_color(s['color'])} deviates from "
                                f"dominant text color {_format_hex_color(dominant_color)} on the same line."
                            ),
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
    if color_outlier_count > 0:
        score += min(20.0, color_outlier_count * 10.0)
        reasons.append(
            f"PDF contains {color_outlier_count} line(s) with mismatched text colors."
        )
    if distinct_fonts >= 6:
        score += min(20.0, (distinct_fonts - 5) * 10.0)
        reasons.append(
            f"PDF uses {distinct_fonts} distinct font variants ({', '.join(sorted(fonts_counter))})."
        )

    return {
        "font_anomaly_score": round(min(100.0, score), 2),
        "font_count": distinct_fonts,
        "fonts_seen": sorted(fonts_counter.keys()),
        "anomalous_snippets": anomalous_snippets[:10],
        "flagged_credentials": flagged_credentials[:15],
        "reasons": reasons,
        "warnings": warnings,
    }
