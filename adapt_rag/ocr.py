"""OCR for scanned pages (pages with no usable text layer).

Uses RapidOCR (PaddleOCR models in ONNX format, runs on CPU, no system install needed). If the
package is missing, OCR is skipped and the page keeps its empty text, so the
rest of the system still works (page-image retrieval only).
"""

from __future__ import annotations

import warnings
from functools import lru_cache


@lru_cache(maxsize=1)
def _engine():
    try:
        from rapidocr import RapidOCR  # rapidocr 3.x (all current Python versions)
    except ImportError:
        try:
            from rapidocr_onnxruntime import RapidOCR  # older package, Python < 3.13
        except ImportError:
            warnings.warn("rapidocr is not installed; scanned pages get no OCR text.")
            return None
    return RapidOCR()


def _results(engine, path: str):
    """(box, text, confidence) triples from either RapidOCR version."""
    out = engine(path)
    if isinstance(out, tuple):  # rapidocr_onnxruntime: (result, elapsed)
        return out[0] or []
    if out is None or out.txts is None:  # rapidocr 3.x: RapidOCROutput
        return []
    return list(zip(out.boxes.tolist(), out.txts, out.scores))


def available() -> bool:
    return _engine() is not None


def ocr_image(path: str, min_confidence: float = 0.5) -> str:
    """Return the text of a page image, one recognised line per output line."""
    engine = _engine()
    if engine is None:
        return ""
    result = _results(engine, path)
    if not result:
        return ""
    lines = []
    for box, text, conf in result:
        if float(conf) < min_confidence:
            continue
        top = min(pt[1] for pt in box)
        left = min(pt[0] for pt in box)
        height = max(pt[1] for pt in box) - top
        lines.append((top, left, height, text))
    # reading order: rows (tolerance of half a line height), then left to right
    lines.sort(key=lambda l: (l[0], l[1]))
    rows: list[list] = []
    for line in lines:
        if rows and abs(line[0] - rows[-1][0][0]) < max(4.0, line[2] * 0.5):
            rows[-1].append(line)
        else:
            rows.append([line])
    return "\n".join(" ".join(l[3] for l in sorted(row, key=lambda l: l[1])) for row in rows)
