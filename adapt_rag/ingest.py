"""PDF ingestion: page text, page screenshots, captions and visual layout signals.

Each PDF is identified by a hash of its bytes, so re-uploading the same file
re-uses the cached screenshots and embeddings instead of recomputing them.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

from .ocr import ocr_image
from .config import Settings, get_settings

# "Figure 1.2", "Fig. 3", "Table 2.1", "Figure A-2", "Chart 4.1" ...
REFERENCE_PATTERN = re.compile(
    r"\b(figure|fig\.?|table|diagram|chart)\s*([A-Z]-\d+|\d+(?:\.\d+)*)",
    re.IGNORECASE,
)

MANIFEST_VERSION = 4


def normalise_kind(kind: str) -> str:
    kind = kind.lower().rstrip(".")
    return "figure" if kind in {"fig", "figure", "diagram", "chart"} else kind


@dataclass
class Caption:
    kind: str  # "figure" or "table"
    number: str  # "1.2", "A-2"
    text: str
    y: float  # vertical position on the page, 0 = top, 1 = bottom


@dataclass
class Page:
    number: int  # 1-based PDF page index
    text: str
    image_path: str
    image_coverage: float  # share of the page area covered by raster images
    n_drawings: int  # number of vector drawing operations (charts, tables)
    captions: list[Caption] = field(default_factory=list)
    image_spans: list[tuple[float, float]] = field(default_factory=list)
    ocr: bool = False  # True when the text came from OCR of the page image

    @property
    def visual_density(self) -> float:
        """0..1 estimate of how much of the page is visual content."""
        vector_score = min(1.0, self.n_drawings / 60)
        return round(min(1.0, max(self.image_coverage, vector_score)), 3)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass
class Document:
    doc_id: str
    name: str
    directory: Path
    pages: list[Page]

    @property
    def has_text(self) -> bool:
        """False for scanned/image-only PDFs (fewer than ~20 words per page)."""
        return sum(p.word_count for p in self.pages) >= 20 * len(self.pages)

    def page(self, number: int) -> Page:
        return self.pages[number - 1]

    def find_reference(self, kind: str, number: str) -> list[int]:
        """Return the pages that hold the figure/table, best guess first.

        Captions are usually placed directly under a figure. When the figure
        fills the bottom of a page the caption is pushed to the top of the next
        page, so a caption near the top of a page with no image above it points
        to the previous page.
        """
        kind = normalise_kind(kind)
        pages: list[int] = []
        for page in self.pages:
            for cap in page.captions:
                if cap.kind != kind or cap.number.lower() != number.lower():
                    continue
                image_above = any(end <= cap.y + 0.03 for _, end in page.image_spans)
                if cap.y < 0.2 and not image_above and page.number > 1 and kind == "figure":
                    previous = self.page(page.number - 1)
                    if previous.visual_density > 0.2:
                        pages.append(previous.number)
                pages.append(page.number)
        seen: set[int] = set()
        return [p for p in pages if not (p in seen or seen.add(p))]


def _file_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def _extract_captions(page: pymupdf.Page) -> list[Caption]:
    # Work line by line: PDF text blocks often merge a caption with the
    # paragraph next to it, which hides it from a block-level check.
    captions = []
    height = page.rect.height or 1
    lines: list[tuple[float, str]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join("".join(span["text"] for span in line["spans"]).split())
            if text:
                lines.append((line["bbox"][1], text))
    for index, (y, text) in enumerate(lines):
        match = REFERENCE_PATTERN.match(text)
        if not match:
            continue
        # A caption may wrap: keep the next line too for keyword search.
        if index + 1 < len(lines):
            text = f"{text} {lines[index + 1][1]}"
        # Skip sentences that merely mention a figure ("Figure 3.3 provides an
        # overview ...") rather than captioning it. A caption's number is
        # followed by a full stop, a bracket or a capitalised title.
        rest = text[match.end():].lstrip()
        if rest and not (rest[0] in ".:(-–" or rest[0].isupper()):
            continue
        kind, number = match.group(1), match.group(2)
        captions.append(
            Caption(
                kind=normalise_kind(kind),
                number=number.rstrip("."),
                text=text[:300],
                y=round(y / height, 3),
            )
        )
    return captions


def _analyse_page(page: pymupdf.Page) -> tuple[float, int, list[tuple[float, float]]]:
    area = page.rect.width * page.rect.height or 1
    height = page.rect.height or 1
    covered = 0.0
    spans = []
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered += max(0.0, (x1 - x0) * (y1 - y0))
        spans.append((round(y0 / height, 3), round(y1 / height, 3)))
    return min(1.0, covered / area), len(page.get_drawings()), spans


def ingest_pdf(
    source: str | Path | bytes,
    name: str | None = None,
    settings: Settings | None = None,
) -> Document:
    """Extract text, render screenshots and collect layout signals for a PDF."""
    settings = settings or get_settings()
    data = Path(source).read_bytes() if not isinstance(source, bytes) else source
    if name is None:
        name = Path(source).name if not isinstance(source, bytes) else "document.pdf"

    doc_id = _file_hash(data)
    directory = settings.cache_dir / doc_id
    manifest_path = directory / "manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") == MANIFEST_VERSION:
            pages = []
            for raw in manifest["pages"]:
                raw["captions"] = [Caption(**c) for c in raw["captions"]]
                raw["image_spans"] = [tuple(s) for s in raw["image_spans"]]
                pages.append(Page(**raw))
            if all(Path(p.image_path).exists() for p in pages):
                return Document(doc_id, manifest["name"], directory, pages)

    images_dir = directory / "pages"
    images_dir.mkdir(parents=True, exist_ok=True)

    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # pymupdf raises several error types
        raise ValueError(f"Could not open '{name}' as a PDF: {exc}") from exc

    pages = []
    with pdf:
        if pdf.page_count == 0:
            raise ValueError(f"'{name}' has no pages.")
        matrix = pymupdf.Matrix(settings.render_zoom, settings.render_zoom)
        for index, pdf_page in enumerate(pdf):
            image_path = images_dir / f"page_{index + 1:04d}.png"
            if not image_path.exists():
                pdf_page.get_pixmap(matrix=matrix).save(str(image_path))
            coverage, n_drawings, spans = _analyse_page(pdf_page)
            text, used_ocr = pdf_page.get_text("text"), False
            if settings.ocr and len(text.split()) < settings.ocr_min_words:
                ocr_text = ocr_image(str(image_path))
                if len(ocr_text.split()) > len(text.split()):
                    text, used_ocr = ocr_text, True
            pages.append(
                Page(
                    number=index + 1,
                    text=text,
                    image_path=str(image_path),
                    image_coverage=round(coverage, 3),
                    n_drawings=n_drawings,
                    captions=_extract_captions(pdf_page),
                    image_spans=spans,
                    ocr=used_ocr,
                )
            )

    manifest = {
        "version": MANIFEST_VERSION,
        "name": name,
        "pages": [asdict(p) for p in pages],
    }
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return Document(doc_id, name, directory, pages)
