"""Evaluation: retrieval metrics (no LLM needed) and optional LLM-as-judge answer scoring.

Eval set format (JSONL), one object per line:
    {"question": "...", "reference_answer": "...",
     "relevant_sources": ["leave_policy.md"], "evidence": "24 days"}

A retrieved chunk counts as relevant if its source is in `relevant_sources` and,
when `evidence` is given, the chunk contains that phrase (case-insensitive).
This makes the metric chunk-level rather than just "right file".
"""

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from citerag.generation.llm import LLM
from citerag.generation.prompts import format_context
from citerag.models import ScoredChunk
from citerag.retrieval.retriever import HybridRetriever


@dataclass
class EvalItem:
    question: str
    reference_answer: str
    relevant_sources: list[str]
    evidence: str | None = None


def load_eval_set(path: str | Path) -> list[EvalItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            items.append(
                EvalItem(d["question"], d.get("reference_answer", ""), d["relevant_sources"], d.get("evidence"))
            )
    return items


def is_relevant(sc: ScoredChunk, item: EvalItem) -> bool:
    source_ok = any(sc.chunk.source.endswith(s) for s in item.relevant_sources)
    if not source_ok:
        return False
    return item.evidence is None or item.evidence.lower() in sc.chunk.text.lower()


def retrieval_metrics(results: list[list[ScoredChunk]], items: list[EvalItem]) -> dict[str, float]:
    hit1, hitk, rr = [], [], []
    for retrieved, item in zip(results, items, strict=True):
        ranks = [i for i, sc in enumerate(retrieved, start=1) if is_relevant(sc, item)]
        first = ranks[0] if ranks else None
        hit1.append(1.0 if first == 1 else 0.0)
        hitk.append(1.0 if first else 0.0)
        rr.append(1.0 / first if first else 0.0)
    return {
        "hit@1": statistics.mean(hit1),
        "hit@k": statistics.mean(hitk),
        "mrr": statistics.mean(rr),
    }


def evaluate_retrieval(retriever: HybridRetriever, items: list[EvalItem], mode: str, top_k: int) -> dict[str, float]:
    results, latencies = [], []
    for item in items:
        t0 = time.perf_counter()
        results.append(retriever.retrieve(item.question, top_k=top_k, mode=mode))
        latencies.append((time.perf_counter() - t0) * 1000)
    metrics = retrieval_metrics(results, items)
    metrics["p50_ms"] = statistics.median(latencies)
    return metrics


JUDGE_PROMPT = """You are grading a RAG system's answer. Return ONLY a JSON object.

Question: {question}

Retrieved context:
{context}

Reference answer: {reference}

System answer: {answer}

Score each from 1 (worst) to 5 (best):
- "faithfulness": is every claim in the system answer supported by the retrieved context?
- "correctness": does the system answer match the reference answer in substance?

Respond as: {{"faithfulness": <1-5>, "correctness": <1-5>, "reason": "<one sentence>"}}"""


def judge_answer(judge: LLM, question: str, context: list[ScoredChunk], reference: str, answer: str) -> dict:
    raw = judge.complete(
        [
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    question=question,
                    context=format_context(context),
                    reference=reference,
                    answer=answer,
                ),
            }
        ]
    )
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
        return {
            "faithfulness": float(data["faithfulness"]),
            "correctness": float(data["correctness"]),
            "reason": str(data.get("reason", "")),
        }
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return {"faithfulness": float("nan"), "correctness": float("nan"), "reason": f"unparseable: {raw[:80]}"}
