"""The adaptive router: decide per question whether to search text, page images, or both.

Signals (all cheap, computed before any image retrieval happens):

1. Explicit reference - the question names "Figure 2.3", "Table 3.1" ... and
   the document has a caption for it. The answer lives on a known page, so
   that page is pinned to the top of the results.
2. Visual intent - words such as "diagram", "chart", "plot", "shown".
3. Text-retrieval confidence - the best hybrid text score. A low score means
   the answer is probably not in the extractable text (scanned page, figure,
   image-only table).
4. Visual density of the best text pages - the answer area is a figure or
   chart even if the question does not say so.

Routes:
    text    - text chunks only (fast, cheap, precise for prose questions)
    visual  - page screenshots ranked by CLIP + caption matching
    hybrid  - fusion of both rankings
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Settings
from .indexes import ChunkHit
from .ingest import REFERENCE_PATTERN, Document, normalise_kind

ROUTES = ("text", "visual", "hybrid")

STRONG_VISUAL_TERMS = {
    "figure", "fig", "figures", "chart", "charts", "graph", "graphs", "diagram",
    "diagrams", "plot", "plots", "image", "images", "picture", "pictures", "photo",
    "illustration", "flowchart", "table", "tables", "screenshot", "visual",
    "visualisation", "visualization", "drawing", "schematic", "infographic",
}
WEAK_VISUAL_TERMS = {
    "show", "shows", "shown", "depicted", "depict", "illustrate", "illustrates",
    "illustrated", "colour", "color", "axis", "axes", "legend", "layout", "look",
    "looks", "workflow", "bar", "pie", "scatter", "trend",
    # "map" is weak: "map projection" is prose, "heat map" is visual.
    "map", "maps",
}


@dataclass
class RouteDecision:
    route: str
    reasons: list[str]
    pinned_pages: list[int] = field(default_factory=list)
    signals: dict[str, float | str | None] = field(default_factory=dict)


def visual_intent(question: str) -> float:
    words = re.findall(r"[a-z]+", question.lower())
    score = sum(1.0 for w in words if w in STRONG_VISUAL_TERMS)
    score += sum(0.3 for w in words if w in WEAK_VISUAL_TERMS)
    return round(min(1.0, score), 2)


def find_reference(question: str) -> tuple[str, str] | None:
    match = REFERENCE_PATTERN.search(question)
    if not match:
        return None
    return normalise_kind(match.group(1)), match.group(2).rstrip(".")


class AdaptiveRouter:
    def __init__(self, settings: Settings):
        self.settings = settings

    def route(self, question: str, doc: Document, text_hits: list[ChunkHit]) -> RouteDecision:
        s = self.settings
        intent = visual_intent(question)
        text_conf = text_hits[0].score if text_hits else 0.0
        top_pages = list(dict.fromkeys(h.chunk.page for h in text_hits))[:3]
        density = (
            sum(doc.page(p).visual_density for p in top_pages) / len(top_pages)
            if top_pages
            else 0.0
        )
        signals = {
            "visual_intent": intent,
            "text_confidence": round(text_conf, 3),
            "top_text_page_visual_density": round(density, 3),
            "reference": None,
        }

        if not doc.has_text:
            return RouteDecision(
                "visual", ["The PDF has almost no extractable text (scanned or image-only)."],
                signals=signals,
            )

        ref = find_reference(question)
        if ref:
            kind, number = ref
            signals["reference"] = f"{kind} {number}"
            pages = doc.find_reference(kind, number)
            if pages:
                where = ", ".join(str(p) for p in pages)
                if kind == "table":
                    return RouteDecision(
                        "hybrid",
                        [f"Question names Table {number}; its caption is on page(s) {where}.",
                         "Tables can be text or images, so both are searched."],
                        pinned_pages=pages, signals=signals,
                    )
                return RouteDecision(
                    "visual",
                    [f"Question names Figure {number}; found on page(s) {where}."],
                    pinned_pages=pages, signals=signals,
                )
            reasons = [f"Question names {kind} {number} but no matching caption was found."]
        else:
            reasons = []

        if intent >= 0.5:
            if text_conf < s.low_text_confidence:
                reasons.append(
                    f"Visual wording (intent {intent}) and weak text match "
                    f"({text_conf:.2f} < {s.low_text_confidence})."
                )
                return RouteDecision("visual", reasons, signals=signals)
            reasons.append(f"Visual wording (intent {intent}) but text also matches well.")
            return RouteDecision("hybrid", reasons, signals=signals)

        if text_conf < s.low_text_confidence:
            reasons.append(
                f"Weak text match ({text_conf:.2f}); searching page images as well."
            )
            return RouteDecision("hybrid", reasons, signals=signals)

        if intent > 0 and density >= s.visual_page_density:
            reasons.append(
                f"Best text pages are visual-heavy (density {density:.2f}) "
                "and the question hints at a visual."
            )
            return RouteDecision("hybrid", reasons, signals=signals)

        reasons.append(
            f"Prose question with a confident text match ({text_conf:.2f})."
        )
        return RouteDecision("text", reasons, signals=signals)
