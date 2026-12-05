"""Lazy, process-wide loading of the retrieval models.

Models are loaded once on first use and shared, so the Streamlit app and the
evaluation script do not reload hundreds of MB of weights on every query.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=2)
def text_encoder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device())


@lru_cache(maxsize=2)
def clip(name: str):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(name).to(device())
    model.eval()
    return CLIPProcessor.from_pretrained(name), model


def encode_texts(name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    vectors = text_encoder(name).encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def _normalise(x):
    import torch

    return torch.nn.functional.normalize(x, p=2, dim=-1)


def clip_encode_images(name: str, image_paths: list[str], batch_size: int = 8) -> np.ndarray:
    """Embed page screenshots into CLIP's shared image-text space."""
    import torch
    from PIL import Image

    processor, model = clip(name)
    out = []
    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            images = [
                Image.open(p).convert("RGB") for p in image_paths[start : start + batch_size]
            ]
            inputs = processor(images=images, return_tensors="pt").to(device())
            pooled = model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
            out.append(_normalise(model.visual_projection(pooled)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def clip_encode_text(name: str, text: str) -> np.ndarray:
    import torch

    processor, model = clip(name)
    with torch.inference_mode():
        inputs = processor(
            text=[text], return_tensors="pt", padding=True, truncation=True
        ).to(device())
        pooled = model.text_model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        ).pooler_output
        return _normalise(model.text_projection(pooled)).cpu().numpy()[0].astype(np.float32)
