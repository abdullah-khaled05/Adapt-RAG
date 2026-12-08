# ADAPT-RAG

**Adaptive retrieval-augmented generation over PDFs.** Some answers in a document live in its
text; others live in figures, charts and tables that text extraction misses or garbles.
ADAPT-RAG routes each question to the right kind of retrieval:

| Route | Searches | Used when |
|---|---|---|
| 📝 **Text** | Hybrid semantic + keyword search over text chunks | Prose questions with a confident text match |
| 🖼️ **Visual** (pixel RAG) | Page screenshots (CLIP) + figure/table captions | The question names a figure/table, or uses visual wording and the text match is weak |
| 🔀 **Hybrid** | Both, merged with reciprocal rank fusion | Visual wording with a good text match, weak matches, or visually dense pages |

A local vision-language model (via [Ollama](https://ollama.com)) then answers from the retrieved
text **and page images**, citing pages.

## Results (sample document, 36 labelled questions)

Share of questions whose answer page is ranked first (Hit@1), and mean reciprocal rank (MRR):

| Strategy | All (36) | Text questions (18) | Visual questions (18) | MRR (all) |
|---|---|---|---|---|
| Text only | 0.47 | 0.78 | 0.17 | 0.61 |
| CLIP page images only (original prototype) | 0.14 | 0.06 | 0.22 | 0.20 |
| Visual (CLIP + captions + references) | 0.47 | 0.06 | 0.89 | 0.53 |
| Hybrid (always both) | 0.56 | 0.17 | 0.94 | 0.62 |
| **Adaptive router (auto)** | **0.86** | **0.78** | **0.94** | **0.91** |

The router picks the correct route for 97% of questions and adds no noticeable latency
(about 0.02 s per question for retrieval on a 4-core CPU). Full tables: [`eval/results/results.md`](eval/results/results.md).
Reproduce with `python -m adapt_rag.evaluate`. Sensitivity to the fusion weights and router
threshold: `python eval/sweep.py` (Hit@1 stays between 0.83 and 0.86 across all settings tried).

### Token cost of each route

Estimated prompt tokens sent to the answer model per question (text + page images;
see [`adapt_rag/tokens.py`](adapt_rag/tokens.py)):

| Strategy | Mean tokens (all) | Text questions | Visual questions | Image tokens (all) |
|---|---|---|---|---|
| Text only | 1,326 | | | 0 |
| Hybrid (always both) | 3,356 | 3,396 | 3,317 | 1,928 |
| **Adaptive router (auto)** | **2,262** | **1,487** | 3,036 | 1,018 |

Routing uses a third fewer tokens than always sending page images (hybrid) while being far more
accurate: text questions skip the ~1,900 image tokens almost entirely.

### Public benchmark (ViDoRe)

`python eval/vidore.py --subset infovqa|docvqa --limit 100` checks page retrieval on
[ViDoRe](https://huggingface.co/vidore) test sets (100 questions over 100 pages; results in
[`eval/results_vidore/`](eval/results_vidore)):

| Set | Text | CLIP | Hybrid | Auto (Hit@1) |
|---|---|---|---|---|
| InfoVQA (infographics, dataset OCR layer) | 0.78 | 0.36 | 0.59 | 0.75 |
| DocVQA (scanned, ADAPT-RAG OCR) | 0.29 | 0.08 | 0.17 | 0.26 |

Without OCR every DocVQA strategy reached only 0.08, since CLIP cannot read small print.

> Caveat: the question set is small and was written for one document, and thresholds were
> checked on the same set. Treat the numbers as indicative.

## Setup (Windows, macOS or Linux; no GPU needed)

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

### Answer generation (optional but recommended)

1. Install Ollama from <https://ollama.com/download> and start it.
2. Pull the default vision-language model (about 3 GB):
   ```bash
   ollama pull qwen2.5vl:3b
   ```
On a laptop CPU, expect roughly 30–90 s per answer. Without Ollama the app still works and
shows the most relevant passage and pages instead of a generated answer.

### Run

```bash
streamlit run app.py
```

Upload a PDF in the sidebar (or use the bundled sample `data/report.pdf`). The first time a
PDF is opened it is rendered and indexed (about 15 s for 68 pages); later visits use the cache in `.cache/`.
Scanned pages (fewer than 20 words of text) are read with OCR (RapidOCR, about 3 s per page on a CPU;
its models, a few MB, download on first use).

## Configuration

Set environment variables to change models without touching code:

| Variable | Default | Purpose |
|---|---|---|
| `ADAPT_RAG_LLM` | `qwen2.5vl:3b` | Ollama model for answers (e.g. `gemma3:4b`, `qwen2.5vl:7b` on a GPU) |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `ADAPT_RAG_TEXT_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Text embedding model |
| `ADAPT_RAG_VISUAL_MODEL` | `openai/clip-vit-base-patch32` | Page-image embedding model |
| `ADAPT_RAG_CACHE` | `.cache` | Where screenshots and embeddings are stored |
| `ADAPT_RAG_OCR` | `1` | Set to `0` to turn off OCR of scanned pages |

Router thresholds and fusion weights live in [`adapt_rag/config.py`](adapt_rag/config.py).

## Project structure

```
adapt_rag/
  config.py      settings (models, thresholds, weights)
  ingest.py      PDF → page text, screenshots, captions, visual-density signals (cached)
  models.py      lazy loading of the embedding models
  indexes.py     TextIndex (dense + TF-IDF), VisualIndex (CLIP), CaptionIndex, rank fusion
  router.py      AdaptiveRouter: chooses text / visual / hybrid and explains why
  ocr.py         OCR for scanned pages (RapidOCR)
  tokens.py      prompt-token estimate per route (text + page images)
  generator.py   OllamaGenerator (vision-language answers) + extractive fallback
  pipeline.py    AdaptRAG: ingest → route → retrieve → generate
  evaluate.py    retrieval metrics (Hit@k, MRR, router accuracy, latency)
app.py           Streamlit interface
eval/            labelled questions, results, sensitivity sweep
tests/           unit tests (pytest)
scripts/         exploration scripts from the prototype
```

## How the router decides

1. **Explicit reference.** "Figure 2.3", "Table 3.1" and similar are matched to the captions found in the PDF,
   and those pages are pinned first. Captions pushed to the top of the next page are traced back
   to the figure's page.
2. **Visual intent.** Words such as *chart, diagram, plot, figure* (strong) or *shown, workflow* (weak).
3. **Text confidence.** The best hybrid text score; a weak score suggests the answer is not in the text.
4. **Visual density.** The share of the best-matching pages covered by images or vector drawings.
5. **No extractable text.** Scanned PDFs always go to the visual route.

Every decision lists its reasons in the app ("Routing decision").

## Tests

```bash
pytest -q
```
