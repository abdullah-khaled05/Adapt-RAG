"""Fast unit tests that need no model downloads."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pymupdf
import pytest

from adapt_rag.config import Settings
from adapt_rag.evaluate import first_hit_rank, route_correct
from adapt_rag.generator import Evidence, ExtractiveGenerator, OllamaGenerator, build_prompt
from adapt_rag.indexes import PageScore, chunk_document, reciprocal_rank_fusion
from adapt_rag.indexes import ChunkHit, Chunk
from adapt_rag.ingest import ingest_pdf
from adapt_rag.router import AdaptiveRouter, find_reference, visual_intent


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(cache_dir=tmp_path / "cache")


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 60, 540, 760), text, fontsize=11)
    doc.save(path)
    return path


def test_ingest_extracts_text_captions_and_caches(tmp_path, settings):
    pdf = make_pdf(tmp_path / "a.pdf", ["Intro text about GNSS tracking.",
                                        "Figure 2.3 Two types of rotation."])
    doc = ingest_pdf(pdf, settings=settings)
    assert len(doc.pages) == 2
    assert Path(doc.pages[0].image_path).exists()
    assert doc.pages[1].captions[0].kind == "figure"
    assert doc.pages[1].captions[0].number == "2.3"
    assert doc.find_reference("fig", "2.3") == [2]
    again = ingest_pdf(pdf, settings=settings)  # served from the manifest
    assert again.doc_id == doc.doc_id


def test_mention_is_not_a_caption(tmp_path, settings):
    pdf = make_pdf(tmp_path / "b.pdf", ["Figure 3.3 provides an overview of phases."])
    assert ingest_pdf(pdf, settings=settings).pages[0].captions == []


def test_invalid_pdf_raises(settings):
    with pytest.raises(ValueError):
        ingest_pdf(b"not a pdf", name="x.pdf", settings=settings)


def test_chunks_respect_page_boundaries(tmp_path, settings):
    words = " ".join(f"w{i}" for i in range(50))
    doc = ingest_pdf(make_pdf(tmp_path / "c.pdf", [words, words]), settings=settings)
    chunks = chunk_document(doc, size=20, overlap=5)
    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text.split()) <= 20 for c in chunks)
    with pytest.raises(ValueError):
        chunk_document(doc, size=10, overlap=10)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Explain Figure 1.2", ("figure", "1.2")),
        ("what is in fig. 3?", ("figure", "3")),
        ("Summarise Table A-2.", ("table", "A-2")),
        ("What sampling rate was used?", None),
    ],
)
def test_find_reference(question, expected):
    assert find_reference(question) == expected


def test_visual_intent():
    assert visual_intent("Which chart shows the trend?") == 1.0
    assert visual_intent("Which map projections were used?") < 0.5
    assert visual_intent("Who was the supervisor?") == 0


def _hit(page: int, score: float) -> ChunkHit:
    return ChunkHit(Chunk(page, "x"), score, score, 0.0)


def test_router_routes(tmp_path, settings):
    words = " ".join(["tracking"] * 40)
    doc = ingest_pdf(make_pdf(tmp_path / "d.pdf", [words, "Figure 1.1 A diagram. " + words]),
                     settings=settings)
    router = AdaptiveRouter(settings)
    ref = router.route("Explain Figure 1.1", doc, [_hit(1, 0.5)])
    assert ref.route == "visual" and ref.pinned_pages == [2]
    assert router.route("What is tracking?", doc, [_hit(1, 0.6)]).route == "text"
    assert router.route("Show the diagram", doc, [_hit(1, 0.1)]).route == "visual"
    assert router.route("Show the diagram", doc, [_hit(1, 0.6)]).route == "hybrid"
    assert router.route("Something unrelated", doc, [_hit(1, 0.05)]).route == "hybrid"


def test_scanned_pdf_routes_visual(tmp_path, settings):
    doc = ingest_pdf(make_pdf(tmp_path / "e.pdf", ["", ""]), settings=settings)
    assert not doc.has_text
    assert AdaptiveRouter(settings).route("anything", doc, []).route == "visual"


def test_rrf_prefers_pages_ranked_high_everywhere():
    a = [PageScore(1, 0.9), PageScore(2, 0.5)]
    b = [PageScore(2, 0.9), PageScore(3, 0.5)]
    assert reciprocal_rank_fusion([a, b])[0].page == 2


def test_metrics_helpers():
    assert first_hit_rank([5, 3, 9], [9, 3]) == 2
    assert first_hit_rank([1], [2]) is None
    assert route_correct("text", "text") and not route_correct("text", "hybrid")
    assert route_correct("visual", "hybrid")


def test_prompt_and_extractive_fallback():
    ev = [Evidence(4, "The rate was 10 Hz.")]
    assert "[Page 4]" in build_prompt("rate?", ev)
    assert "(p. 4)" in ExtractiveGenerator().generate("rate?", ev)


def test_ollama_generator_against_fake_server(settings):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # /api/tags
            body = json.dumps({"models": [{"name": settings.llm_model}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # /api/chat streaming
            length = int(self.headers["Content-Length"])
            Handler.payload = json.loads(self.rfile.read(length))
            self.send_response(200)
            self.end_headers()
            for token in ["10 Hz ", "(p. 42)"]:
                self.wfile.write(json.dumps({"message": {"content": token}}).encode() + b"\n")
            self.wfile.write(json.dumps({"done": True}).encode() + b"\n")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        settings.ollama_url = f"http://127.0.0.1:{server.server_port}"
        gen = OllamaGenerator(settings)
        assert gen.available()[0]
        assert gen.generate("rate?", [Evidence(42, "10 Hz")]) == "10 Hz (p. 42)"
        assert Handler.payload["model"] == settings.llm_model
    finally:
        server.shutdown()


def test_ollama_unavailable_message(settings):
    settings.ollama_url = "http://127.0.0.1:9"
    ok, message = OllamaGenerator(settings).available()
    assert not ok and "ollama" in message.lower()


def test_image_tokens_follow_qwen_patch_rule(tmp_path):
    from PIL import Image

    from adapt_rag.tokens import image_tokens, text_tokens

    path = tmp_path / "page.png"
    Image.new("RGB", (2048, 1400)).save(path)
    # shrunk to 1024 x 700 -> rounded to 1036 x 700 -> 37 x 25 patches + 2 markers
    assert image_tokens(str(path), 1024) == 37 * 25 + 2
    assert text_tokens("abcd" * 10) == 10


def test_ocr_reads_scanned_page(tmp_path):
    import pymupdf
    import pytest

    from adapt_rag import ocr
    from adapt_rag.config import Settings
    from adapt_rag.ingest import ingest_pdf

    if not ocr.available():
        pytest.skip("rapidocr-onnxruntime not installed")
    # make a "scanned" PDF: text rendered to an image, no text layer
    src = pymupdf.open()
    page = src.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 520, 300),
                        "Quarterly revenue rose to 42 million dollars in the northern region "
                        "while operating costs fell sharply.", fontsize=16)
    pix = page.get_pixmap(dpi=150)
    scan = pymupdf.open()
    scan.new_page(width=page.rect.width, height=page.rect.height).insert_image(
        page.rect, stream=pix.tobytes("png"))
    doc = ingest_pdf(scan.tobytes(), name="scan.pdf", settings=Settings(cache_dir=tmp_path))
    assert doc.pages[0].ocr
    assert "revenue" in doc.pages[0].text.lower()
