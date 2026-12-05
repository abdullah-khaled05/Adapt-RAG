
from pathlib import Path

import pymupdf
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


from pixel_retriever import (
    build_pixel_index,
    search_pixel_pages,
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "report.pdf"
IMAGE_DIR = BASE_DIR / "screenshots"

st.set_page_config(
    page_title="ADAPT-RAG MVP",
    page_icon="📄",
    layout="wide",
)

# --------------------------------------------------
# 2. Extract text from PDF pages
# --------------------------------------------------

@st.cache_data
def load_document(pdf_path, modified_time):
    doc = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(doc):
        pages.append({
            "page_number": page_number + 1,
            "text": page.get_text("text"),
        })

    doc.close()
    return pages


# --------------------------------------------------
# 3. Split page text into smaller chunks
# --------------------------------------------------

def create_chunks(pages, chunk_size=180, overlap=40):
    chunks = []

    for page in pages:
        words = page["text"].split()

        if not words:
            continue

        start = 0

        while start < len(words):
            end = start + chunk_size

            chunks.append({
                "page_number": page["page_number"],
                "text": " ".join(words[start:end]),
            })

            if end >= len(words):
                break

            start = end - overlap

    return chunks


# --------------------------------------------------
# 4. Retrieve relevant text or pages
# --------------------------------------------------

def rank_items(query, items, text_key):
    if not items:
        return []

    documents = [item[text_key] for item in items]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )

    try:
        matrix = vectorizer.fit_transform(documents + [query])
    except ValueError:
        return []

    query_vector = matrix[-1]
    document_vectors = matrix[:-1]

    scores = cosine_similarity(
        query_vector,
        document_vectors,
    ).flatten()

    ranked_indices = scores.argsort()[::-1]

    return [
        (items[i], float(scores[i]))
        for i in ranked_indices
        if scores[i] > 0
    ]


# --------------------------------------------------
# 5. Query-aware router
# --------------------------------------------------

VISUAL_KEYWORDS = [
    "chart", "graph", "diagram", "figure", "plot",
    "image", "visual", "screenshot", "flowchart",
    "table", "draw", "shown", "illustration",
]


def route_query(query):
    words = query.lower().replace("-", " ").split()

    if any(
        keyword in words
        for keyword in VISUAL_KEYWORDS
    ):
        return "PIXEL RAG"

    return "TEXT RAG"


# --------------------------------------------------
# 6. Main application
# --------------------------------------------------

st.title("ADAPT-RAG")
st.caption(
    "Adaptive retrieval: choose between text retrieval "
    "and rendered PDF page retrieval."
)

if not PDF_PATH.exists():
    st.error(f"PDF not found: {PDF_PATH}")
    st.stop()

pages = load_document(
    str(PDF_PATH),
    PDF_PATH.stat().st_mtime,
)

chunks = create_chunks(pages)

if not chunks:
    st.warning(
        "No extractable text was found. "
        "This PDF may be scanned or image-based."
    )

query = st.text_input(
    "Ask a question about your PDF",
    placeholder="Example: Explain the main findings",
)

@st.cache_resource
def get_pixel_index():
    return build_pixel_index()

if st.button("Search document", type="primary"):
    if not query.strip():
        st.warning("Please enter a question first.")
        st.stop()

    route = route_query(query)

    st.subheader("Retrieval decision")
    st.info(f"Selected route: {route}")

    if route == "TEXT RAG":
        results = rank_items(query, chunks, "text")

        st.subheader("Retrieved text evidence")

        if not results:
            st.warning("No matching text was found.")
        else:
            for item, score in results[:5]:
                with st.expander(
                    f"Page {item['page_number']} | Score: {score:.3f}",
                    expanded=True,
                ):
                    st.write(item["text"])

   
    else:
        st.subheader("Pixel RAG: Visual Retrieval")

        with st.spinner("Searching page images..."):
            image_paths, image_embeddings = get_pixel_index()

            results = search_pixel_pages(
                query,
                image_paths,
                image_embeddings,
                top_k=3,
            )

        for result in results:
            st.markdown(
                f"### {result['page']} | "
                f"Similarity: {result['score']:.3f}"
            )

            st.image(
                result["image_path"],
                caption=f"Retrieved {result['page']}",
                use_container_width=True,
            )
