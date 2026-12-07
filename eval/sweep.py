"""Sensitivity analysis for the router threshold and hybrid fusion weights.

    python eval/sweep.py

Indexes are built once; each setting only re-runs retrieval. Because the
same 36 questions are used for tuning and testing, treat the best setting
as indicative, not as a held-out result.
"""

from __future__ import annotations

import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapt_rag.config import ROOT_DIR  # noqa: E402
from adapt_rag.evaluate import first_hit_rank  # noqa: E402
from adapt_rag.pipeline import AdaptRAG  # noqa: E402
from adapt_rag.router import AdaptiveRouter  # noqa: E402


def score(rag: AdaptRAG, questions: list[dict], strategy: str) -> tuple[float, float]:
    ranks = []
    for q in questions:
        pages = [p.page for p in rag.retrieve(q["question"], strategy, k=10).pages]
        ranks.append(first_hit_rank(pages, q["gold_pages"]))
    hit1 = sum(r == 1 for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    return round(hit1, 3), round(mrr, 3)


def main() -> None:
    spec = json.loads((ROOT_DIR / "eval" / "questions.json").read_text(encoding="utf-8"))
    questions = spec["questions"]
    rag = AdaptRAG(ROOT_DIR / spec["document"])
    base = rag.settings
    rows = []

    for weights in itertools.product([1.0], [0.0, 0.25, 0.5, 1.0], [0.25, 0.5, 1.0]):
        rag.settings = replace(base, hybrid_weights=weights)
        hyb = score(rag, questions, "hybrid")
        auto = score(rag, questions, "auto")
        rows.append({"hybrid_weights": weights, "hybrid": hyb, "auto": auto})
        print(f"weights={weights}  hybrid Hit@1/MRR={hyb}  auto Hit@1/MRR={auto}")

    print()
    rag.settings = base
    for threshold in [0.15, 0.2, 0.25, 0.3, 0.35]:
        rag.settings = replace(base, low_text_confidence=threshold)
        rag.router = AdaptiveRouter(rag.settings)
        auto = score(rag, questions, "auto")
        rows.append({"low_text_confidence": threshold, "auto": auto})
        print(f"low_text_confidence={threshold}  auto Hit@1/MRR={auto}")

    out = ROOT_DIR / "eval" / "results" / "sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
