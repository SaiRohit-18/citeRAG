"""Test doubles: deterministic fake embedder/LLM so tests need no model downloads or API keys."""

import hashlib
import math
import re
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from citerag.config import Settings
from citerag.models import ScoredChunk
from citerag.pipeline import RAGPipeline
from citerag.retrieval.retriever import HybridRetriever
from citerag.retrieval.vector_store import VectorStore

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


class HashingEmbedder:
    """Bag-of-words hashed into a fixed-size, L2-normalised vector."""

    dim = 256

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class ReverseReranker:
    """Deliberately reverses order, so tests can prove the rerank stage actually ran."""

    def rerank(self, query, candidates: list[ScoredChunk], top_k):
        out = list(reversed(candidates))[:top_k]
        for c in out:
            c.scores["rerank"] = 0.0
        return out


class FakeLLM:
    def __init__(self, answer="Full-time employees get 24 days [1]. See also [2] and [99]."):
        self.answer = answer
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        return self.answer


@pytest.fixture
def settings():
    return Settings(chunk_size=400, chunk_overlap=50, top_k=3, candidate_k=10)


@pytest.fixture
def store():
    return VectorStore(QdrantClient(":memory:"), "test", HashingEmbedder.dim)


@pytest.fixture
def retriever(store):
    return HybridRetriever(HashingEmbedder(), store, reranker=None, candidate_k=10)


@pytest.fixture
def pipeline(retriever, settings):
    p = RAGPipeline(retriever, FakeLLM(), settings)
    p.ingest(SAMPLE_DIR)
    return p
