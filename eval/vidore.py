"""Retrieval evaluation on ViDoRe page-retrieval benchmarks.

ViDoRe (from the ColPali paper) pairs each question with one document page.
All pages of a subset are packed into one PDF, and every strategy must find the
question's page among them. Test-split answers are hidden, so only retrieval
is scored (Hit@1/3/5, MRR).

Subsets:
    docvqa   scanned business documents, no text layer -> tests the scanned-PDF path
             (text comes from ADAPT-RAG's own OCR; set ADAPT_RAG_OCR=0 to disable it)
    infovqa  infographics; the dataset's OCR is added as an invisible text layer,
             so text, visual and hybrid retrieval can all be compared

Usage:
    python eval/vidore.py --subset infovqa --limit 100
    python eval/vidore.py --subset docvqa
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import random
import sys
import time
from pathlib import Path

import pymupdf
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapt_rag.evaluate import EVAL_STRATEGIES, first_hit_rank, summarise  # noqa: E402
from adapt_rag.pipeline import AdaptRAG  # noqa: E402

REPOS = {
    "docvqa": "vidore/docvqa_test_subsampled",
    "infovqa": "vidore/infovqa_test_subsampled",
}
PAGE_MAX_PT = 842  # longest page side in points (A4 height)


def load_subset(subset: str):
    path = hf_hub_download(REPOS[subset], "data/test-00000-of-00001.parquet", repo_type="dataset")
    return pq.read_table(path).to_pylist()


def ocr_lines(raw: str | None):
    """InfoVQA OCR: a list of Textract JSON pages -> (text, left, top, width, height) in 0..1."""
    if not raw:
        return []
    try:
        pages = ast.literal_eval(raw)
        lines = []
        for page in pages:
            for block in json.loads(page).get("LINE", []):
                box = block["Geometry"]["BoundingBox"]
                lines.append((block["Text"], box["Left"], box["Top"], box["Width"], box["Height"]))
        return lines
    except (ValueError, SyntaxError, KeyError):
        return []


def build_pdf(rows: list[dict], out: Path) -> None:
    """One PDF page per unique image; OCR lines (if any) as invisible text."""
    doc = pymupdf.open()
    for row in rows:
        data = row["image"]["bytes"]
        w, h = Image.open(io.BytesIO(data)).size
        scale = PAGE_MAX_PT / max(w, h)
        pw, ph = w * scale, h * scale
        page = doc.new_page(width=pw, height=ph)
        page.insert_image(page.rect, stream=data)
        for text, left, top, width, height in ocr_lines(row.get("ocr")):
            size = max(4.0, height * ph * 0.8)
            page.insert_text((left * pw, (top + height) * ph), text, fontsize=size, render_mode=3)
    doc.save(out, garbage=3, deflate=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", choices=REPOS, default="infovqa")
    ap.add_argument("--limit", type=int, default=0, help="use only N questions (0 = all 500)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results_vidore")
    args = ap.parse_args()

    rows = load_subset(args.subset)
    if args.limit:
        rows = random.Random(args.seed).sample(rows, args.limit)

    # each unique image becomes one page; remember which page answers which question
    page_of, pages = {}, []
    for row in rows:
        key = row["image_filename"]
        if key not in page_of:
            page_of[key] = len(pages) + 1
            pages.append(row)

    out_dir = args.out / args.subset
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / "corpus.pdf"
    print(f"Building a {len(pages)}-page PDF from {len(rows)} questions ...")
    build_pdf(pages, pdf)

    t0 = time.perf_counter()
    rag = AdaptRAG(pdf.read_bytes(), name=f"vidore_{args.subset}.pdf")
    rag.retrieve("warm up", "hybrid")
    n_ocr = sum(p.ocr for p in rag.doc.pages)
    source = (f"ADAPT-RAG OCR on {n_ocr} pages" if n_ocr else
              "dataset OCR (invisible text layer)" if rag.doc.has_text else "none (scanned, OCR off)")
    print(f"Indexed in {time.perf_counter() - t0:.1f} s (text: {source})")

    results_rows = []
    for i, row in enumerate(rows, 1):
        gold = [page_of[row["image_filename"]]]
        for strategy in EVAL_STRATEGIES:
            t1 = time.perf_counter()
            r = rag.retrieve(row["query"], strategy, k=10)
            results_rows.append({
                "id": row["questionId"], "strategy": strategy, "route": r.route,
                "rank": first_hit_rank([p.page for p in r.pages], gold),
                "latency_s": time.perf_counter() - t1,
            })
        if i % 50 == 0:
            print(f"  {i}/{len(rows)} questions")

    summary = {
        "subset": args.subset, "questions": len(rows), "pages": len(pages),
        "text_source": source,
        "strategies": {s: summarise([r for r in results_rows if r["strategy"] == s])
                       for s in EVAL_STRATEGIES},
        "auto_routes": {route: sum(1 for r in results_rows if r["strategy"] == "auto" and r["route"] == route)
                        for route in ("text", "visual", "hybrid")},
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [f"# ViDoRe {args.subset}: {len(rows)} questions over {len(pages)} pages", "",
             f"Text: {source}", "",
             "| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (s) |", "|---|---|---|---|---|---|"]
    for s, m in summary["strategies"].items():
        lines.append(f"| {s} | {m['hit@1']} | {m['hit@3']} | {m['hit@5']} | {m['mrr']} | {m['latency_s']} |")
    lines += ["", f"Auto routes: {summary['auto_routes']}"]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
