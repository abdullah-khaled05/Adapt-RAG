"""ADAPT-RAG Streamlit app.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import streamlit as st

from adapt_rag import STRATEGIES, AdaptRAG, get_settings
from adapt_rag.generator import ExtractiveGenerator
from adapt_rag.tokens import estimate as estimate_tokens

SAMPLE_PDF = Path(__file__).resolve().parent / "data" / "report.pdf"
ROUTE_LABELS = {
    "text": "📝 Text RAG",
    "visual": "🖼️ Pixel RAG (page images)",
    "hybrid": "🔀 Hybrid (text + page images)",
}
MODE_LABELS = {
    "auto": "Auto (adaptive router)",
    "text": "Text only",
    "visual": "Page images only",
    "hybrid": "Hybrid",
    "clip": "CLIP baseline (no captions)",
}

st.set_page_config(page_title="ADAPT-RAG", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=3)
def load_pipeline(pdf_bytes: bytes, name: str, _key: str) -> AdaptRAG:
    rag = AdaptRAG(pdf_bytes, name=name)
    # Load the query encoders now, so the first question is not slowed down
    # by model loading (tens of seconds on a CPU).
    rag.retrieve("warm up", "hybrid")
    return rag


# ---------------------------------------------------------------- sidebar
settings = get_settings()
with st.sidebar:
    st.header("Document")
    upload = st.file_uploader("Upload a PDF", type=["pdf"])
    if upload is not None:
        pdf_bytes, pdf_name = upload.getvalue(), upload.name
    elif SAMPLE_PDF.exists():
        pdf_bytes, pdf_name = SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name
        st.caption(f"Using the sample document `{pdf_name}`.")
    else:
        st.info("Upload a PDF to begin.")
        st.stop()

    st.header("Retrieval")
    mode = st.selectbox(
        "Mode", STRATEGIES, format_func=MODE_LABELS.get,
        help="Auto lets the router choose per question. The others force one route "
             "(useful for comparing approaches).",
    )
    generate = st.toggle("Generate an answer", value=True,
                         help="Uses a local model through Ollama. Off = retrieval only.")

    st.header("Models")
    st.caption(f"Text: `{settings.text_model}`")
    st.caption(f"Page images: `{settings.visual_model}`")
    st.caption(f"Answers: `{settings.llm_model}` via Ollama")

# ---------------------------------------------------------------- indexing
key = hashlib.sha1(pdf_bytes).hexdigest()
with st.spinner(f"Indexing {pdf_name} (first time only)…"):
    try:
        rag = load_pipeline(pdf_bytes, pdf_name, key)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

doc = rag.doc
n_figures = sum(len(p.captions) for p in doc.pages)
st.title("ADAPT-RAG")
st.caption(
    "Adaptive retrieval-augmented generation over PDFs: each question is routed to "
    "text retrieval, page-image retrieval, or both."
)
c1, c2, c3 = st.columns(3)
c1.metric("Pages", len(doc.pages))
c2.metric("Text chunks", len(rag.text_index.chunks))
c3.metric("Figure / table captions", n_figures)
n_ocr = sum(p.ocr for p in doc.pages)
if n_ocr:
    st.caption(f"Text for {n_ocr} scanned page(s) was read with OCR.")
if not doc.has_text and not n_ocr:
    st.warning("This PDF has little extractable text (it may be scanned), "
               "so questions will be answered from page images.")

gen, gen_status = rag.generator()
if generate and isinstance(gen, ExtractiveGenerator):
    st.info(f"Answer model unavailable: {gen_status} Showing the best passage instead.")

# ---------------------------------------------------------------- question
with st.form("ask"):
    question = st.text_input(
        "Ask a question about the document",
        placeholder="e.g. What does Figure 2.3 show?  /  What sampling rate was used?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    t0 = time.perf_counter()
    retrieval = rag.retrieve(question, mode)
    retrieve_s = time.perf_counter() - t0
    decision = retrieval.decision

    st.subheader("Routing decision")
    st.markdown(f"**{ROUTE_LABELS[decision.route]}**  ·  retrieved in {retrieve_s:.2f} s")
    for reason in decision.reasons:
        st.markdown(f"- {reason}")
    with st.expander("Router signals"):
        st.json(decision.signals)

    evidence = rag.evidence_for(retrieval)
    tok = estimate_tokens(question, evidence, settings)
    st.caption(f"Estimated prompt size: {tok['total_tokens']:,} tokens "
               f"({tok['text_tokens']:,} text + {tok['image_tokens']:,} from {tok['n_images']} page image(s))")
    if generate:
        st.subheader("Answer")
        t1 = time.perf_counter()
        try:
            st.write_stream(gen.stream(question, evidence))
        except Exception as exc:  # network errors, model errors
            st.error(f"Answer generation failed: {exc}")
            st.write_stream(ExtractiveGenerator().stream(question, evidence))
        usage = getattr(gen, "last_usage", {})
        used = (f" · {usage['prompt_tokens']:,} prompt + {usage['output_tokens']:,} answer tokens"
                if usage.get("prompt_tokens") else "")
        st.caption(f"{gen.name} · {time.perf_counter() - t1:.1f} s{used}")

    st.subheader("Evidence")
    tab_pages, tab_text = st.tabs(["Pages", "Text passages"])
    with tab_pages:
        cols = st.columns(3)
        for col, page in zip(cols, retrieval.pages[:3]):
            with col:
                st.image(doc.page(page.page).image_path, use_container_width=True)
                st.caption(f"Page {page.page} · score {page.score:.3f}")
    with tab_text:
        shown = 0
        for hit in retrieval.chunks:
            if shown == 5:
                break
            shown += 1
            with st.expander(f"Page {hit.chunk.page} · score {hit.score:.3f} "
                             f"(semantic {hit.dense:.2f}, keyword {hit.lexical:.2f})",
                             expanded=shown == 1):
                st.write(hit.chunk.text)
