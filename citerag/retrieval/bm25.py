"""In-memory BM25 keyword index.

Dense embeddings miss exact terms (policy numbers, product names, acronyms);
BM25 catches them. Rebuilt from the vector store at startup, which is fine up to
roughly a few hundred thousand chunks. Beyond that, switch to Qdrant sparse vectors.
"""

import re

from rank_bm25 import BM25Plus

from citerag.models import Chunk, ScoredChunk

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """BM25+ variant: unlike classic Okapi BM25, its IDF never hits zero on small corpora
    (e.g. a term found in half of a two-document index), so tiny uploads still work."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._token_sets: list[set[str]] = []
        self._bm25: BM25Plus | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        corpus = [tokenize(c.text) for c in self.chunks]
        self._token_sets = [set(toks) for toks in corpus]
        self._bm25 = BM25Plus(corpus) if corpus else None

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        query_set = set(tokens)
        # BM25+ gives every document a small floor score, so keep only real keyword matches
        matches = [i for i, toks in enumerate(self._token_sets) if toks & query_set]
        ranked = sorted(matches, key=lambda i: scores[i], reverse=True)[:k]
        return [
            ScoredChunk(chunk=self.chunks[i], score=float(scores[i]), scores={"bm25": float(scores[i])}) for i in ranked
        ]
