"""Reciprocal Rank Fusion (Cormack et al., 2009).

Combines ranked lists using only rank positions, so BM25 scores (unbounded) and
cosine similarities (0..1) can be merged without any score normalisation.
"""

from citerag.models import ScoredChunk


def reciprocal_rank_fusion(result_lists: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    fused: dict[str, ScoredChunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk.id
            if cid not in fused:
                fused[cid] = ScoredChunk(chunk=item.chunk, score=0.0, scores={})
            fused[cid].score += 1.0 / (k + rank)
            fused[cid].scores.update(item.scores)
    ranked = sorted(fused.values(), key=lambda s: s.score, reverse=True)
    for item in ranked:
        item.scores["rrf"] = item.score
    return ranked
