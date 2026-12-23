"""Thin wrapper around Qdrant for storing and searching chunk embeddings."""

from collections.abc import Iterator

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from citerag.models import Chunk, ScoredChunk


def _to_chunk(point_id, payload: dict) -> Chunk:
    return Chunk(
        id=str(point_id),
        text=payload["text"],
        source=payload["source"],
        page=payload.get("page"),
        chunk_index=payload.get("chunk_index", 0),
    )


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    @classmethod
    def from_settings(cls, url: str | None, path: str, collection: str, dim: int) -> "VectorStore":
        client = QdrantClient(url=url) if url else QdrantClient(path=path)
        return cls(client, collection, dim)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch_size: int = 256) -> None:
        for start in range(0, len(chunks), batch_size):
            points = [
                PointStruct(
                    id=c.id,
                    vector=v,
                    payload={
                        "text": c.text,
                        "source": c.source,
                        "page": c.page,
                        "chunk_index": c.chunk_index,
                    },
                )
                for c, v in zip(
                    chunks[start : start + batch_size],
                    vectors[start : start + batch_size],
                    strict=True,
                )
            ]
            self.client.upsert(self.collection, points=points)

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]:
        result = self.client.query_points(self.collection, query=vector, limit=k, with_payload=True)
        return [
            ScoredChunk(chunk=_to_chunk(p.id, p.payload), score=p.score, scores={"dense": p.score})
            for p in result.points
        ]

    def iter_all(self, batch_size: int = 512) -> Iterator[Chunk]:
        """Stream every stored chunk (used to build the BM25 index at startup)."""
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=batch_size, offset=offset, with_payload=True)
            for p in points:
                yield _to_chunk(p.id, p.payload)
            if offset is None:
                break

    def count(self) -> int:
        return self.client.count(self.collection).count

    def reset(self) -> None:
        self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE)
        )
