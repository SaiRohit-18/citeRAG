"""Compare retrieval strategies on an eval set, and optionally score generated answers.

    python -m scripts.evaluate                 # retrieval metrics only (free, no API key)
    python -m scripts.evaluate --judge         # + LLM-as-judge faithfulness/correctness

Writes a Markdown report to eval/results.md.
"""

import argparse
import math
import statistics
from datetime import date
from pathlib import Path

from citerag.config import get_settings
from citerag.evaluation import evaluate_retrieval, judge_answer, load_eval_set
from citerag.pipeline import RAGPipeline, build_llm
from citerag.retrieval.retriever import MODES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", default="eval/eval_set.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--judge", action="store_true", help="Also generate answers and grade them with an LLM")
    parser.add_argument("--judge-mode", default="hybrid_rerank", choices=MODES)
    parser.add_argument("--out", default="eval/results.md")
    args = parser.parse_args()

    settings = get_settings()
    items = load_eval_set(args.eval_set)
    pipeline = RAGPipeline.from_settings(settings, with_llm=args.judge)
    retriever = pipeline.retriever
    if retriever.store.count() == 0:
        raise SystemExit("Index is empty. Run: python -m scripts.ingest data/sample --reset")

    lines = [
        f"# Evaluation results ({date.today().isoformat()})",
        "",
        f"- Eval set: `{args.eval_set}` ({len(items)} questions), top_k = {args.top_k}",
        f"- Embeddings: `{settings.embedding_model}` · Reranker: `{settings.reranker_model}`",
        "",
        "## Retrieval",
        "",
        "| Mode | Hit@1 | Hit@k | MRR | p50 latency (ms) |",
        "|---|---|---|---|---|",
    ]
    modes = [m for m in MODES if m != "hybrid_rerank" or retriever.reranker is not None]
    for mode in modes:
        m = evaluate_retrieval(retriever, items, mode, args.top_k)
        row = f"| {mode} | {m['hit@1']:.2f} | {m['hit@k']:.2f} | {m['mrr']:.3f} | {m['p50_ms']:.0f} |"
        print(row)
        lines.append(row)

    if args.judge:
        judge = build_llm(settings)
        faith, correct, misses = [], [], []
        for item in items:
            ctx = retriever.retrieve(item.question, top_k=args.top_k, mode=args.judge_mode)
            resp = pipeline.query(item.question, top_k=args.top_k, mode=args.judge_mode)
            score = judge_answer(judge, item.question, ctx, item.reference_answer, resp.answer)
            if not math.isnan(score["faithfulness"]):
                faith.append(score["faithfulness"])
                correct.append(score["correctness"])
            if score["correctness"] < 4 or math.isnan(score["correctness"]):
                misses.append((item.question, resp.answer, score["reason"]))
        lines += [
            "",
            f"## Answer quality (mode = `{args.judge_mode}`, judge = `{settings.llm_model}`)",
            "",
            f"- Faithfulness (1-5): **{statistics.mean(faith):.2f}**" if faith else "- Faithfulness: n/a",
            f"- Correctness (1-5): **{statistics.mean(correct):.2f}**" if correct else "- Correctness: n/a",
            f"- Graded: {len(faith)}/{len(items)}",
        ]
        if misses:
            lines += ["", "### Low-scoring answers", ""]
            for q, a, reason in misses:
                lines.append(f"- **Q:** {q}\n  - **A:** {a}\n  - **Judge:** {reason}")
        print("\n".join(lines[-6:]))

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
