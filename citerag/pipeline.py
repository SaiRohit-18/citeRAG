"""End-to-end RAG pipeline: ingest -> retrieve -> generate with citations."""

import re
import time
from pathlib import Path

from citerag.config import Settings
from citerag.generation.llm import LLM, OpenAICompatibleLLM
from citerag.generation.prompts import build_messages
from citerag.ingest.chunking import chunk_documents
from citerag.ingest.loaders import load_directory
from citerag.models import Citation, QueryResponse, ScoredChunk
from citerag.retrieval.embeddings import SentenceTransformerEmbedder
from citerag.retrieval.reranker import CrossEncoderReranker
from citerag.retrieval.retriever import HybridRetriever
from citerag.retrieval.vector_store import VectorStore

_CITATION_RE = re.compile(r"\[(\d+)\]")


def extract_citations(answer: str, chunks: list[ScoredChunk], snippet_len: int = 200) -> list[Citation]:
    """Return a Citation for each valid [n] marker the model actually used, in order of first use."""
    seen: list[int] = []
    for match in _CITATION_RE.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(chunks) and n not in seen:
            seen.append(n)
    citations = []
    for n in seen:
        chunk = chunks[n - 1].chunk
        snippet = chunk.text[:snippet_len] + ("…" if len(chunk.text) > snippet_len else "")
        citations.append(Citation(ref=n, source=chunk.source, page=chunk.page, snippet=snippet))
    return citations


def build_retriever(settings: Settings) -> HybridRetriever:
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    store = VectorStore.from_settings(settings.qdrant_url, settings.qdrant_path, settings.collection, embedder.dim)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.use_reranker else None
    return HybridRetriever(embedder, store, reranker, candidate_k=settings.candidate_k, rrf_k=settings.rrf_k)


def build_llm(settings: Settings) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        settings.llm_temperature,
        settings.llm_max_tokens,
    )


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLM | None, settings: Settings):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings, with_llm: bool = True) -> "RAGPipeline":
        return cls(build_retriever(settings), build_llm(settings) if with_llm else None, settings)

    def ingest(self, directory: str | Path, reset: bool = False) -> tuple[int, int]:
        docs = load_directory(directory)
        chunks = chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        if reset:
            self.retriever.store.reset()
        self.retriever.add(chunks)
        return len({d.source for d in docs}), len(chunks)

    def query(self, question: str, top_k: int | None = None, mode: str = "hybrid_rerank") -> QueryResponse:
        top_k = top_k or self.settings.top_k

        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(question, top_k=top_k, mode=mode)
        t1 = time.perf_counter()

        if self.llm is None:
            raise RuntimeError("Pipeline was built without an LLM; cannot generate answers.")
        if not chunks:
            answer = "I don't know based on the provided documents."
        else:
            answer = self.llm.complete(build_messages(question, chunks))
        t2 = time.perf_counter()

        return QueryResponse(
            answer=answer,
            citations=extract_citations(answer, chunks),
            mode=mode,
            latency_ms={
                "retrieval": round((t1 - t0) * 1000, 1),
                "generation": round((t2 - t1) * 1000, 1),
                "total": round((t2 - t0) * 1000, 1),
            },
        )
