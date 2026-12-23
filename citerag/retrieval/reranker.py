"""Cross-encoder reranking: slower than embeddings, but reads query and chunk together,
so it is much better at deciding which of ~20 candidates actually answer the question."""

from typing import Protocol

from citerag.models import ScoredChunk


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        for cand, score in zip(candidates, scores, strict=True):
            cand.score = float(score)
            cand.scores["rerank"] = float(score)
        return sorted(candidates, key=lambda c: c.score, reverse=True)[:top_k]
