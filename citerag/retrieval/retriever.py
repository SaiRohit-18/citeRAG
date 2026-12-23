"""Hybrid retriever: dense + BM25 -> RRF fusion -> optional cross-encoder rerank."""

from citerag.models import Chunk, ScoredChunk
from citerag.retrieval.bm25 import BM25Index
from citerag.retrieval.embeddings import Embedder
from citerag.retrieval.fusion import reciprocal_rank_fusion
from citerag.retrieval.reranker import Reranker
from citerag.retrieval.vector_store import VectorStore

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker | None = None,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.bm25 = BM25Index()
        self.refresh_keyword_index()

    def refresh_keyword_index(self) -> None:
        self.bm25.build(list(self.store.iter_all()))

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.store.upsert(chunks, vectors)
        self.refresh_keyword_index()

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> list[ScoredChunk]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

        if mode == "bm25":
            return self.bm25.search(query, top_k)

        dense = self.store.search(self.embedder.embed_query(query), self.candidate_k)
        if mode == "dense":
            return dense[:top_k]

        fused = reciprocal_rank_fusion([dense, self.bm25.search(query, self.candidate_k)], k=self.rrf_k)
        if mode == "hybrid_rerank" and self.reranker is not None:
            return self.reranker.rerank(query, fused[: self.candidate_k], top_k)
        return fused[:top_k]
