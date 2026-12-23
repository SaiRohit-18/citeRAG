"""Shared data types and API schemas."""

from dataclasses import dataclass, field

from pydantic import BaseModel, Field


@dataclass
class Document:
    """A loaded source file (or one page of a PDF)."""

    text: str
    source: str
    page: int | None = None


@dataclass
class Chunk:
    """A piece of a document that gets embedded and retrieved."""

    id: str
    text: str
    source: str
    page: int | None = None
    chunk_index: int = 0


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    scores: dict[str, float] = field(default_factory=dict)  # per-stage scores, for debugging


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    mode: str = Field("hybrid_rerank", pattern="^(dense|bm25|hybrid|hybrid_rerank)$")


class Citation(BaseModel):
    ref: int
    source: str
    page: int | None = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    mode: str
    latency_ms: dict[str, float]


class IngestResponse(BaseModel):
    files: int
    chunks: int
