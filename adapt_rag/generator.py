"""Answer generation from retrieved evidence.

`OllamaGenerator` sends the question, the retrieved text and (for visual or
hybrid routes) the page screenshots to a local vision-language model served by
Ollama. When Ollama is not running, `ExtractiveGenerator` returns the most
relevant passage instead so the app still works offline.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterator
from dataclasses import dataclass

import requests
from PIL import Image

from .config import Settings

SYSTEM_PROMPT = (
    "You answer questions about a PDF document using ONLY the evidence provided "
    "(text excerpts and page images). Cite the page for every claim as (p. N). "
    "If the evidence does not contain the answer, say you could not find it in the "
    "document. Be concise: 2-6 sentences unless a list is clearer."
)


@dataclass
class Evidence:
    page: int
    text: str
    image_path: str | None = None


def build_prompt(question: str, evidence: list[Evidence]) -> str:
    parts = []
    for ev in evidence:
        if ev.text.strip():
            parts.append(f"[Page {ev.page}]\n{ev.text.strip()}")
    images = [ev.page for ev in evidence if ev.image_path]
    image_note = (
        f"\n\nPage images attached (in order): {', '.join(f'page {p}' for p in images)}."
        if images
        else ""
    )
    context = "\n\n".join(parts) if parts else "(no text excerpts)"
    return f"Evidence:\n{context}{image_note}\n\nQuestion: {question}\nAnswer:"


def encode_image(path: str, max_side: int) -> str:
    image = Image.open(path).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


class OllamaGenerator:
    name = "ollama"

    def __init__(self, settings: Settings):
        self.settings = settings
        # Exact token counts reported by Ollama for the last answer.
        self.last_usage: dict[str, int] = {}

    def available(self) -> tuple[bool, str]:
        try:
            resp = requests.get(f"{self.settings.ollama_url}/api/tags", timeout=3)
            resp.raise_for_status()
        except requests.RequestException:
            return False, (
                f"Ollama is not reachable at {self.settings.ollama_url}. "
                "Install it from https://ollama.com and run `ollama serve`."
            )
        names = {m.get("name", "") for m in resp.json().get("models", [])}
        wanted = self.settings.llm_model
        if wanted not in names and f"{wanted}:latest" not in names:
            return False, f"Model '{wanted}' is not pulled. Run: ollama pull {wanted}"
        return True, "ok"

    def stream(self, question: str, evidence: list[Evidence]) -> Iterator[str]:
        s = self.settings
        images = [
            encode_image(ev.image_path, s.llm_image_max_side)
            for ev in evidence
            if ev.image_path
        ][: s.llm_max_images]
        user = {"role": "user", "content": build_prompt(question, evidence)}
        if images:
            user["images"] = images
        self.last_usage = {}
        payload = {
            "model": s.llm_model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, user],
            "stream": True,
            "options": {"temperature": 0.1, "num_ctx": s.llm_num_ctx},
        }
        with requests.post(
            f"{s.ollama_url}/api/chat", json=payload, stream=True, timeout=s.llm_timeout_s
        ) as resp:
            if resp.status_code != 200:
                try:
                    detail = resp.json().get("error", resp.text)
                except ValueError:
                    detail = resp.text
                raise RuntimeError(
                    f"Ollama returned HTTP {resp.status_code} for model "
                    f"'{s.llm_model}': {detail}"
                )
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(data["error"])
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    self.last_usage = {
                        "prompt_tokens": data.get("prompt_eval_count", 0),
                        "output_tokens": data.get("eval_count", 0),
                    }
                    break

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        return "".join(self.stream(question, evidence))


class ExtractiveGenerator:
    """Fallback when no LLM is available: quote the best passage."""

    name = "extractive"

    def stream(self, question: str, evidence: list[Evidence]) -> Iterator[str]:
        yield self.generate(question, evidence)

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        with_text = [ev for ev in evidence if ev.text.strip()]
        if not with_text:
            pages = ", ".join(str(ev.page) for ev in evidence)
            return f"No text answer available. The most relevant page images are: {pages}."
        best = with_text[0]
        snippet = " ".join(best.text.split()[:120])
        return f"Most relevant passage (p. {best.page}): “{snippet}…”"
