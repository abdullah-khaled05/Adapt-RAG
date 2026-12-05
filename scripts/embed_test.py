import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL = "Qwen/Qwen3-VL-Embedding-2B"

print("Loading model...")

processor = AutoProcessor.from_pretrained(MODEL)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.float32
)

print("Model loaded!")