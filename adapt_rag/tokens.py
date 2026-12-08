"""Estimate how many tokens the answer model receives for a question.

The point of adaptive routing is to send page images (expensive) only when a
question needs them. This module turns the evidence chosen for each route into
a token estimate, so routes can be compared without running the model:

* Text: about 4 characters per token (typical for English with Qwen-style
  BPE tokenizers). When Ollama is used, its exact `prompt_eval_count` is also
  recorded, which can be used to check this estimate.
* Images: Qwen2.5-VL splits an image into 14 px patches and merges 2x2 of them,
  so one token covers 28x28 pixels. The image is first shrunk to
  `llm_image_max_side`, and each side is rounded to a multiple of 28.
"""

from __future__ import annotations

import math
from functools import lru_cache

from PIL import Image

from .config import Settings
from .generator import SYSTEM_PROMPT, Evidence, build_prompt

CHARS_PER_TOKEN = 4.0
PATCH = 28  # pixels per image token side (14 px patch x 2x2 merge)
IMAGE_EXTRA_TOKENS = 2  # vision start / end markers


def text_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


@lru_cache(maxsize=4096)
def image_tokens(path: str, max_side: int) -> int:
    with Image.open(path) as im:
        w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    w, h = w * scale, h * scale
    w = max(PATCH, round(w / PATCH) * PATCH)
    h = max(PATCH, round(h / PATCH) * PATCH)
    return (w // PATCH) * (h // PATCH) + IMAGE_EXTRA_TOKENS


def estimate(question: str, evidence: list[Evidence], settings: Settings) -> dict:
    """Prompt tokens split into text and image parts (as sent by OllamaGenerator)."""
    text = text_tokens(SYSTEM_PROMPT) + text_tokens(build_prompt(question, evidence))
    paths = [ev.image_path for ev in evidence if ev.image_path][: settings.llm_max_images]
    image = sum(image_tokens(p, settings.llm_image_max_side) for p in paths)
    return {"text_tokens": text, "image_tokens": image, "total_tokens": text + image,
            "n_images": len(paths)}
