"""Evaluate retrieval strategies (and optionally answers) on a labelled question set.

Usage:
    python -m adapt_rag.evaluate                       # retrieval only
    python -m adapt_rag.evaluate --answers             # also generate answers (needs Ollama)
    python -m adapt_rag.evaluate --questions eval/questions.json --out eval/results

Metrics (per strategy, overall and per question type):
    Hit@k  - share of questions with at least one gold page in the top k pages
    MRR    - mean reciprocal rank of the first gold page (top 10)
    Route accuracy (auto only) - text questions routed to "text";
                                 visual questions routed to "visual" or "hybrid"
    Latency - mean retrieval time per question (seconds)
    Tokens  - estimated prompt tokens the answer model would receive
              (text + page images; see adapt_rag/tokens.py)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from .config import ROOT_DIR
from .pipeline import AdaptRAG
from .tokens import estimate as estimate_tokens

EVAL_STRATEGIES = ("text", "clip", "visual", "hybrid", "auto")
KS = (1, 3, 5)


def first_hit_rank(pages: list[int], gold: list[int]) -> int | None:
    for rank, page in enumerate(pages, start=1):
        if page in gold:
            return rank
    return None


def route_correct(qtype: str, route: str) -> bool:
    return route == "text" if qtype == "text" else route in ("visual", "hybrid")


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    out = {"n": n}
    for k in KS:
        out[f"hit@{k}"] = round(sum(r["rank"] is not None and r["rank"] <= k for r in rows) / n, 3)
    out["mrr"] = round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3)
    out["latency_s"] = round(statistics.mean(r["latency_s"] for r in rows), 3)
    if "tokens" in rows[0]:
        out["tokens"] = round(statistics.mean(r["tokens"] for r in rows))
        out["image_tokens"] = round(statistics.mean(r["image_tokens"] for r in rows))
    return out


def run(questions_path: Path, out_dir: Path, answers: bool = False) -> dict:
    spec = json.loads(questions_path.read_text(encoding="utf-8"))
    pdf = ROOT_DIR / spec["document"]
    rag = AdaptRAG(pdf)
    rag.retrieve("warm up", "hybrid")  # load models before timing

    rows: list[dict] = []
    for q in spec["questions"]:
        for strategy in EVAL_STRATEGIES:
            t0 = time.perf_counter()
            r = rag.retrieve(q["question"], strategy, k=10)
            latency = time.perf_counter() - t0
            pages = [p.page for p in r.pages]
            tok = estimate_tokens(q["question"], rag.evidence_for(r), rag.settings)
            rows.append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "reference": q["reference"],
                    "strategy": strategy,
                    "route": r.route,
                    "rank": first_hit_rank(pages, q["gold_pages"]),
                    "top5": pages[:5],
                    "gold": q["gold_pages"],
                    "latency_s": latency,
                    "tokens": tok["total_tokens"],
                    "image_tokens": tok["image_tokens"],
                    "reasons": " | ".join(r.decision.reasons),
                }
            )

    results: dict = {"strategies": {}, "router": {}, "build_timings_s": rag.build_timings}
    for strategy in EVAL_STRATEGIES:
        sub = [r for r in rows if r["strategy"] == strategy]
        results["strategies"][strategy] = {
            "all": summarise(sub),
            "text_questions": summarise([r for r in sub if r["type"] == "text"]),
            "visual_questions": summarise([r for r in sub if r["type"] == "visual"]),
            "visual_with_reference": summarise(
                [r for r in sub if r["type"] == "visual" and r["reference"]]
            ),
            "visual_no_reference": summarise(
                [r for r in sub if r["type"] == "visual" and not r["reference"]]
            ),
        }

    auto = [r for r in rows if r["strategy"] == "auto"]
    results["router"] = {
        "accuracy": round(sum(route_correct(r["type"], r["route"]) for r in auto) / len(auto), 3),
        "route_counts": {
            t: {route: sum(1 for r in auto if r["type"] == t and r["route"] == route)
                for route in ("text", "visual", "hybrid")}
            for t in ("text", "visual")
        },
    }

    if answers:
        results["answers"] = evaluate_answers(rag, spec["questions"])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(out_dir / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "latency_s": round(r["latency_s"], 4)})
    (out_dir / "results.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def evaluate_answers(rag: AdaptRAG, questions: list[dict]) -> dict:
    gen, message = rag.generator()
    if gen.name != "ollama":
        return {"skipped": message}
    scored, latencies, details = [], [], []
    for q in questions:
        if not q.get("answer_keywords"):
            continue
        try:
            ans = rag.answer(q["question"], "auto")
        except Exception as exc:  # keep going; report the failure
            print(f"{q['id']}: generation failed: {exc}")
            details.append({"id": q["id"], "correct": False, "error": str(exc)})
            scored.append(False)
            continue
        usage = ans.usage
        ok = all(kw.lower() in ans.text.lower() for kw in q["answer_keywords"])
        scored.append(ok)
        latencies.append(ans.timings["generate_s"])
        details.append({"id": q["id"], "correct": ok, "route": ans.retrieval.route,
                        "estimated_prompt_tokens": estimate_tokens(
                            q["question"], ans.evidence, rag.settings)["total_tokens"],
                        **usage, "answer": ans.text})
        print(f"{q['id']}: {'OK ' if ok else 'MISS'} {ans.timings['generate_s']:.0f}s"
              f"  {usage.get('prompt_tokens', '?')} prompt tokens")
    errors = [d["error"] for d in details if "error" in d]
    if errors and len(errors) == len(details):
        return {"skipped": f"Every generation failed. First error: {errors[0]}"}
    return {
        "model": rag.settings.llm_model,
        "n": len(scored),
        "keyword_accuracy": round(sum(scored) / len(scored), 3) if scored else None,
        "mean_generation_s": round(statistics.mean(latencies), 1) if latencies else None,
        "mean_prompt_tokens": round(statistics.mean(
            d["prompt_tokens"] for d in details if d.get("prompt_tokens"))) if any(
            d.get("prompt_tokens") for d in details) else None,
        "details": details,
    }


def to_markdown(results: dict) -> str:
    lines = ["# ADAPT-RAG retrieval evaluation", ""]
    header = "| Strategy | Subset | n | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (s) | Tokens | Image tokens |"
    lines += [header, "|---|---|---|---|---|---|---|---|---|---|"]
    for strategy, subsets in results["strategies"].items():
        for subset, m in subsets.items():
            if not m:
                continue
            lines.append(
                f"| {strategy} | {subset} | {m['n']} | {m['hit@1']:.2f} | {m['hit@3']:.2f} "
                f"| {m['hit@5']:.2f} | {m['mrr']:.2f} | {m['latency_s']:.3f} "
                f"| {m.get('tokens', '')} | {m.get('image_tokens', '')} |"
            )
    router = results["router"]
    lines += ["", f"**Router accuracy:** {router['accuracy']:.2f}", ""]
    lines += ["| Question type | → text | → visual | → hybrid |", "|---|---|---|---|"]
    for qtype, counts in router["route_counts"].items():
        lines.append(f"| {qtype} | {counts['text']} | {counts['visual']} | {counts['hybrid']} |")
    if "answers" in results:
        a = results["answers"]
        lines += ["", "## Answer quality", ""]
        if "skipped" in a:
            lines.append(f"Skipped: {a['skipped']}")
        else:
            lines.append(
                f"Model `{a['model']}`: keyword accuracy {a['keyword_accuracy']} on {a['n']} "
                f"questions, mean generation time {a['mean_generation_s']} s, "
                f"mean prompt tokens (reported by Ollama) {a.get('mean_prompt_tokens')}."
            )
    lines += ["", "Build times (s): " + ", ".join(
        f"{k}={v:.1f}" for k, v in results["build_timings_s"].items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=ROOT_DIR / "eval" / "questions.json")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "eval" / "results")
    parser.add_argument("--answers", action="store_true", help="also generate and score answers")
    args = parser.parse_args()
    results = run(args.questions, args.out, answers=args.answers)
    print(to_markdown(results))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
