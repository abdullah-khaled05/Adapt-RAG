"""ADAPT-RAG: adaptive retrieval over PDF text and rendered page images."""

from .config import Settings, get_settings
from .pipeline import STRATEGIES, AdaptRAG, Answer, Retrieval

__all__ = ["AdaptRAG", "Answer", "Retrieval", "STRATEGIES", "Settings", "get_settings"]
