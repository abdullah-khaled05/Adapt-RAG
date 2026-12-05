
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "screenshots"

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading CLIP on: {DEVICE}")

processor = CLIPProcessor.from_pretrained(MODEL_NAME)
model = CLIPModel.from_pretrained(MODEL_NAME)
model.to(DEVICE)
model.eval()


import re


def extract_reference(query):
    """
    Detect references such as:
    Figure 1.2
    Fig. 2.3
    Table 4.1
    Diagram 3.2
    """
    pattern = (
        r"\b(?:figure|fig\.?|table|diagram|chart)"
        r"\s*(\d+(?:\.\d+)*)\b"
    )

    match = re.search(pattern, query, re.IGNORECASE)

    if match:
        return match.group(0).lower().replace(".", "").strip(), (
            match.group(1)
        )

    return None, None


def normalize_embeddings(embeddings):
    """Normalize vectors so dot product equals cosine similarity."""
    return torch.nn.functional.normalize(
        embeddings, p=2, dim=-1
    )



@torch.inference_mode()
def embed_images(image_paths):
    """Convert page images into normalized visual vectors."""
    images = [
        Image.open(path).convert("RGB")
        for path in image_paths
    ]

    inputs = processor(
        images=images,
        return_tensors="pt",
        padding=True,
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Get the image encoder output.
    outputs = model.vision_model(**inputs)

    # Project the pooled image features into CLIP's
    # shared image-text embedding space.
    features = model.visual_projection(outputs.pooler_output)

    features = normalize_embeddings(features)

    return features.cpu().numpy()



@torch.inference_mode()
def embed_query(query):
    """Convert a text query into CLIP's shared vector space."""
    inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True,
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    outputs = model.text_model(**inputs)

    features = model.text_projection(outputs.pooler_output)

    features = normalize_embeddings(features)

    return features.cpu().numpy()[0]



def build_pixel_index():
    """Create an in-memory index of the rendered PDF pages."""
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    image_paths = sorted(
        IMAGE_DIR.glob("*.png"),
        key=lambda path: int(
            path.stem.split("_")[-1]
        ) if path.stem.split("_")[-1].isdigit()
        else path.stem,
    )

    if not image_paths:
        raise ValueError(
            f"No PNG images found in {IMAGE_DIR}"
        )

    embeddings = embed_images(image_paths)

    return image_paths, embeddings


def search_pixel_pages(query, image_paths, embeddings, top_k=3):
    """Retrieve pages by visual similarity to the question."""
    query_vector = embed_query(query)

    # Both query and image vectors are normalized.
    scores = embeddings @ query_vector

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "image_path": str(image_paths[index]),
            "page": image_paths[index].stem,
            "score": float(scores[index]),
        })

    return results
