import pytest

from citerag.models import Chunk, ScoredChunk
from citerag.retrieval.bm25 import BM25Index, tokenize
from citerag.retrieval.fusion import reciprocal_rank_fusion
from citerag.retrieval.retriever import HybridRetriever
from tests.conftest import HashingEmbedder, ReverseReranker


def _sc(cid: str, score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=cid, text=cid, source="s"), score=score)


def test_rrf_rewards_items_ranked_high_in_both_lists():
    a = [_sc("x"), _sc("y"), _sc("z")]
    b = [_sc("y"), _sc("w"), _sc("x")]
    fused = [s.chunk.id for s in reciprocal_rank_fusion([a, b], k=60)]
    assert fused[0] == "y"  # rank 2 + rank 1 beats rank 1 + rank 3
    assert set(fused) == {"x", "y", "z", "w"}


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the FIN-210 policy?") == ["fin", "210", "policy"]


def test_bm25_finds_exact_terms():
    idx = BM25Index()
    idx.build(
        [
            Chunk(id="1", text="Passwords need 14 characters", source="sec"),
            Chunk(id="2", text="Hotel cap is INR 7,000 in metros", source="fin"),
        ]
    )
    assert idx.search("hotel cap", k=1)[0].chunk.id == "2"
    assert idx.search("zzz unknown", k=5) == []


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_retriever_modes_return_relevant_chunk(pipeline, mode):
    results = pipeline.retriever.retrieve("minimum password length characters", top_k=3, mode=mode)
    assert results
    assert any(r.chunk.source == "it_security_policy.md" for r in results)


def test_rerank_stage_is_applied(store):
    retriever = HybridRetriever(HashingEmbedder(), store, reranker=ReverseReranker(), candidate_k=5)
    retriever.add(
        [Chunk(id=f"00000000-0000-0000-0000-00000000000{i}", text=f"leave days {i}", source="s") for i in range(5)]
    )
    plain = retriever.retrieve("leave days", top_k=5, mode="hybrid")
    reranked = retriever.retrieve("leave days", top_k=5, mode="hybrid_rerank")
    assert all("rerank" in r.scores for r in reranked)
    assert [r.chunk.id for r in reranked] == [r.chunk.id for r in reversed(plain)]


def test_invalid_mode_raises(pipeline):
    with pytest.raises(ValueError):
        pipeline.retriever.retrieve("q", mode="magic")


def test_reingest_is_idempotent(pipeline):
    from tests.conftest import SAMPLE_DIR

    before = pipeline.retriever.store.count()
    pipeline.ingest(SAMPLE_DIR)
    assert pipeline.retriever.store.count() == before
