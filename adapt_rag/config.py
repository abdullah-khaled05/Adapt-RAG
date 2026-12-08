"""Central settings for ADAPT-RAG.

Every value can be overridden with an environment variable, so the same code
runs on a CPU-only laptop (the defaults) or on a GPU machine with bigger models.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # Where rendered pages, embeddings and manifests are stored.
    cache_dir: Path = field(
        default_factory=lambda: Path(_env("ADAPT_RAG_CACHE", str(ROOT_DIR / ".cache")))
    )

    # Retrieval models (small enough for CPU inference).
    text_model: str = field(
        default_factory=lambda: _env(
            "ADAPT_RAG_TEXT_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    visual_model: str = field(
        default_factory=lambda: _env(
            "ADAPT_RAG_VISUAL_MODEL", "openai/clip-vit-base-patch32"
        )
    )

    # Answer generation through a local Ollama server.
    llm_model: str = field(default_factory=lambda: _env("ADAPT_RAG_LLM", "qwen2.5vl:3b"))
    ollama_url: str = field(
        default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434")
    )
    llm_timeout_s: int = 600
    # Context window requested from Ollama. Its default (4096) is too small for
    # two page images plus text excerpts.
    llm_num_ctx: int = field(default_factory=lambda: int(_env("ADAPT_RAG_NUM_CTX", "8192")))
    # Page images sent to the vision-language model are downscaled to this
    # longest side; smaller images keep CPU generation time reasonable.
    llm_image_max_side: int = 1024
    llm_max_images: int = 2

    # Ingestion.
    render_zoom: float = 2.0  # 2x = 144 dpi page screenshots
    # OCR pages whose text layer has fewer words than this (scanned pages).
    # Set ADAPT_RAG_OCR=0 to turn it off.
    ocr: bool = field(default_factory=lambda: _env("ADAPT_RAG_OCR", "1") != "0")
    ocr_min_words: int = 20

    # Text chunking (in words).
    chunk_size: int = 180
    chunk_overlap: int = 40

    # Hybrid text scoring: dense (semantic) vs lexical (TF-IDF) weight.
    dense_weight: float = 0.6

    # Reciprocal-rank-fusion weights for the hybrid route:
    # (text ranking, CLIP page-image ranking, caption ranking).
    hybrid_weights: tuple[float, float, float] = (1.0, 0.5, 1.0)

    # Number of pages returned to the generator.
    top_k: int = 5

    # Router thresholds (see adapt_rag/router.py for how they are used).
    low_text_confidence: float = 0.25
    visual_page_density: float = 0.35


def get_settings() -> Settings:
    return Settings()
