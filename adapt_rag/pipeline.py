"""End-to-end ADAPT-RAG pipeline: ingest -> route -> retrieve -> generate."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, get_settings
from .generator import Evidence, ExtractiveGenerator, OllamaGenerator
from .indexes import (
    CaptionIndex,
    ChunkHit,
    PageScore,
    TextIndex,
    VisualIndex,
    reciprocal_rank_fusion,
)
from .ingest import Document, ingest_pdf
from .router import AdaptiveRouter, RouteDecision

# "clip" is the pure page-image baseline (the original pixel_retriever);
# "visual" adds caption matching and reference pinning on top of it.
STRATEGIES = ("auto", "text", "visual", "hybrid", "clip")


@dataclass
class Retrieval:
    question: str
    strategy: str
    decision: RouteDecision
    pages: list[PageScore]
    chunks: list[ChunkHit]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def route(self) -> str:
        return self.decision.route


@dataclass
class Answer:
    text: str
    retrieval: Retrieval
    generator: str
    evidence: list[Evidence]
    timings: dict[str, float]
    usage: dict[str, int] = field(default_factory=dict)  # tokens reported by Ollama


def _pin(pages: list[PageScore], pinned: list[int]) -> list[PageScore]:
    if not pinned:
        return pages
    top = max((p.score for p in pages), default=1.0) + 1.0
    head = [PageScore(p, top - i * 1e-3) for i, p in enumerate(pinned)]
    return head + [p for p in pages if p.page not in pinned]


class AdaptRAG:
    def __init__(
        self,
        pdf: str | Path | bytes,
        name: str | None = None,
        settings: Settings | None = None,
        load_visual: bool = True,
    ):
        self.settings = settings or get_settings()
        timings = {}
        t0 = time.perf_counter()
        self.doc: Document = ingest_pdf(pdf, name=name, settings=self.settings)
        timings["ingest_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.text_index = TextIndex(self.doc, self.settings)
        timings["text_index_s"] = time.perf_counter() - t0

        self.caption_index = CaptionIndex(self.doc)
        self._visual_index: VisualIndex | None = None
        if load_visual:
            t0 = time.perf_counter()
            _ = self.visual_index
            timings["visual_index_s"] = time.perf_counter() - t0
        self.build_timings = timings
        self.router = AdaptiveRouter(self.settings)

    @property
    def visual_index(self) -> VisualIndex:
        if self._visual_index is None:
            self._visual_index = VisualIndex(self.doc, self.settings)
        return self._visual_index

    # ------------------------------------------------------------------ retrieval

    def retrieve(self, question: str, strategy: str = "auto", k: int | None = None) -> Retrieval:
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        question = question.strip()
        if not question:
            raise ValueError("question is empty")
        k = k or self.settings.top_k
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        text_pages, chunks = self.text_index.rank_pages(question, k=20)
        timings["text_search_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        decision = self.router.route(question, self.doc, chunks)
        timings["route_s"] = time.perf_counter() - t0

        route = decision.route if strategy == "auto" else strategy
        if strategy != "auto":
            decision = RouteDecision(
                route if route != "clip" else "visual",
                [f"Route forced to '{strategy}' by the user."],
                pinned_pages=decision.pinned_pages if strategy in ("visual", "hybrid") else [],
                signals=decision.signals,
            )

        t0 = time.perf_counter()
        if route == "text":
            pages = text_pages
        elif route == "clip":
            pages = self.visual_index.rank_pages(question, k=20)
        else:
            clip_pages = self.visual_index.rank_pages(question, k=20)
            caption_pages = self.caption_index.rank_pages(question, k=20)
            if route == "visual":
                pages = reciprocal_rank_fusion([clip_pages, caption_pages])
            else:  # hybrid
                pages = reciprocal_rank_fusion(
                    [text_pages, clip_pages, caption_pages],
                    weights=list(self.settings.hybrid_weights),
                )
            pages = _pin(pages, decision.pinned_pages)
        timings["page_search_s"] = time.perf_counter() - t0

        return Retrieval(question, strategy, decision, pages[:k], chunks, timings)

    # ------------------------------------------------------------------ generation

    def evidence_for(self, retrieval: Retrieval) -> list[Evidence]:
        route = retrieval.decision.route
        top_pages = [p.page for p in retrieval.pages]
        if route == "text":
            seen, evidence = set(), []
            for hit in retrieval.chunks:
                if hit.chunk.text in seen:
                    continue
                seen.add(hit.chunk.text)
                evidence.append(Evidence(hit.chunk.page, hit.chunk.text))
                if len(evidence) == self.settings.top_k:
                    break
            return evidence

        n_images = self.settings.llm_max_images
        evidence = [
            Evidence(p, " ".join(self.doc.page(p).text.split()[:250]), self.doc.page(p).image_path)
            for p in top_pages[:n_images]
        ]
        if route == "hybrid":
            used = {ev.page for ev in evidence}
            for hit in retrieval.chunks[:4]:
                if hit.chunk.page not in used:
                    evidence.append(Evidence(hit.chunk.page, hit.chunk.text))
        return evidence

    def generator(self):
        ollama = OllamaGenerator(self.settings)
        ok, message = ollama.available()
        return (ollama, message) if ok else (ExtractiveGenerator(), message)

    def answer_stream(
        self, question: str, strategy: str = "auto"
    ) -> tuple[Retrieval, list[Evidence], str, Iterator[str]]:
        retrieval = self.retrieve(question, strategy)
        evidence = self.evidence_for(retrieval)
        gen, _ = self.generator()
        return retrieval, evidence, gen.name, gen.stream(question, evidence)

    def answer(self, question: str, strategy: str = "auto") -> Answer:
        t0 = time.perf_counter()
        retrieval = self.retrieve(question, strategy)
        evidence = self.evidence_for(retrieval)
        gen, _ = self.generator()
        t1 = time.perf_counter()
        text = "".join(gen.stream(question, evidence))
        timings = dict(retrieval.timings)
        timings["retrieve_s"] = t1 - t0
        timings["generate_s"] = time.perf_counter() - t1
        usage = dict(getattr(gen, "last_usage", {}))
        return Answer(text, retrieval, gen.name, evidence, timings, usage)
