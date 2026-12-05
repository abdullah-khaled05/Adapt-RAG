"""Text (hybrid dense + lexical) and visual (CLIP page image) indexes.

Both indexes cache their embeddings next to the document's manifest, keyed by
model name, so an index is only built once per document and model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import models
from .config import Settings
from .ingest import Document


@dataclass
class Chunk:
    page: int
    text: str


@dataclass
class ChunkHit:
    chunk: Chunk
    score: float  # hybrid score used for ranking
    dense: float
    lexical: float


@dataclass
class PageScore:
    page: int
    score: float


def _cache_name(prefix: str, model: str) -> str:
    return f"{prefix}__{re.sub(r'[^A-Za-z0-9]+', '_', model)}.npy"


def chunk_document(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Split each page into overlapping windows of words.

    Chunks never cross a page boundary so every hit can be cited by page.
    """
    if overlap >= size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    chunks = []
    for page in doc.pages:
        words = page.text.split()
        start = 0
        while start < len(words):
            chunks.append(Chunk(page.number, " ".join(words[start : start + size])))
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks


def _rank_pages(page_scores: dict[int, float]) -> list[PageScore]:
    ranked = sorted(page_scores.items(), key=lambda kv: kv[1], reverse=True)
    return [PageScore(page, float(score)) for page, score in ranked]


class TextIndex:
    """Hybrid retrieval: semantic embeddings plus TF-IDF keyword matching.

    Dense vectors match paraphrases ("how long was the game"), while TF-IDF
    keeps exact terms such as acronyms and numbers ("IFAB", "59.95") that
    small embedding models often blur.
    """

    def __init__(self, doc: Document, settings: Settings):
        self.settings = settings
        self.chunks = chunk_document(doc, settings.chunk_size, settings.chunk_overlap)
        texts = [c.text for c in self.chunks]

        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.tfidf = self.vectorizer.fit_transform(texts) if texts else None

        cache = doc.directory / _cache_name("text", settings.text_model)
        if texts and cache.exists() and np.load(cache).shape[0] == len(texts):
            self.dense = np.load(cache)
        elif texts:
            self.dense = models.encode_texts(settings.text_model, texts)
            np.save(cache, self.dense)
        else:
            self.dense = np.zeros((0, 1), dtype=np.float32)

    def search(self, query: str, k: int = 10) -> list[ChunkHit]:
        if not self.chunks:
            return []
        q = models.encode_texts(self.settings.text_model, [query])[0]
        dense = self.dense @ q
        lexical = (self.tfidf @ self.vectorizer.transform([query]).T).toarray().ravel()
        w = self.settings.dense_weight
        hybrid = w * dense + (1 - w) * lexical
        order = np.argsort(-hybrid)[:k]
        return [
            ChunkHit(self.chunks[i], float(hybrid[i]), float(dense[i]), float(lexical[i]))
            for i in order
        ]

    def rank_pages(self, query: str, k: int = 10) -> tuple[list[PageScore], list[ChunkHit]]:
        """Page ranking = best chunk score on that page."""
        hits = self.search(query, k=max(k * 4, 20))
        best: dict[int, float] = {}
        for hit in hits:
            best[hit.chunk.page] = max(best.get(hit.chunk.page, -1.0), hit.score)
        return _rank_pages(best)[:k], hits


class VisualIndex:
    """Page-screenshot retrieval with CLIP (the "pixel RAG" path)."""

    def __init__(self, doc: Document, settings: Settings):
        self.settings = settings
        self.pages = [p.number for p in doc.pages]
        paths = [p.image_path for p in doc.pages]
        cache = doc.directory / _cache_name("image", settings.visual_model)
        if cache.exists() and np.load(cache).shape[0] == len(paths):
            self.embeddings = np.load(cache)
        else:
            self.embeddings = models.clip_encode_images(settings.visual_model, paths)
            np.save(cache, self.embeddings)

    def rank_pages(self, query: str, k: int = 10) -> list[PageScore]:
        q = models.clip_encode_text(self.settings.visual_model, query)
        scores = self.embeddings @ q
        return _rank_pages({p: s for p, s in zip(self.pages, scores)})[:k]


class CaptionIndex:
    """Keyword search over figure/table captions only.

    A light-weight way to find a figure from its description ("the workflow
    diagram") when no figure number is given.
    """

    def __init__(self, doc: Document):
        self.entries: list[tuple[int, str]] = []
        for page in doc.pages:
            for cap in page.captions:
                self.entries.append((page.number, cap.text))
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.matrix = (
            self.vectorizer.fit_transform([t for _, t in self.entries])
            if self.entries
            else None
        )
        self.doc = doc

    def rank_pages(self, query: str, k: int = 10) -> list[PageScore]:
        if self.matrix is None:
            return []
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        best: dict[int, float] = {}
        for (page, text), score in zip(self.entries, scores):
            if score <= 0:
                continue
            # Route a caption that spilled onto the next page back to its figure.
            cap_match = next(
                (c for c in self.doc.page(page).captions if c.text == text), None
            )
            targets = (
                self.doc.find_reference(cap_match.kind, cap_match.number)
                if cap_match
                else [page]
            ) or [page]
            for rank, target in enumerate(targets):
                best[target] = max(best.get(target, 0.0), float(score) * (1 - 0.1 * rank))
        return _rank_pages(best)[:k]


def reciprocal_rank_fusion(
    rankings: list[list[PageScore]], k: int = 60, weights: list[float] | None = None
) -> list[PageScore]:
    """Merge several page rankings (Cormack et al., 2009)."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking):
            fused[item.page] = fused.get(item.page, 0.0) + weight / (k + rank + 1)
    return _rank_pages(fused)
