"""Recursive character chunking that keeps paragraphs and sentences together where possible."""

import re
import uuid

from citerag.models import Chunk, Document

_SEPARATORS = ["\n\n", "\n", ". ", " "]
_NAMESPACE = uuid.UUID("6f1c2a8e-3b4d-4e5f-9a7b-1c2d3e4f5a6b")


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    """Split text into pieces no longer than `size`, preferring the coarsest separator."""
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i : i + size] for i in range(0, len(text), size)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split(text, size, rest)

    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) > size:
            pieces.extend(_split(piece, size, rest))
        elif piece:
            pieces.append(piece)
    return pieces


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Greedily merge small pieces into chunks, carrying `overlap` chars of context forward."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # start the overlap at a word boundary
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            # drop the overlap if it would push this chunk over the size limit
            current = tail if len(tail) + len(piece) <= size else ""
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_id(source: str, page: int | None, index: int) -> str:
    """Deterministic ID, so re-ingesting the same file overwrites instead of duplicating."""
    return str(uuid.uuid5(_NAMESPACE, f"{source}|{page}|{index}"))


def chunk_documents(docs: list[Document], size: int = 800, overlap: int = 120) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    for doc in docs:
        text = re.sub(r"[ \t]+", " ", doc.text)
        for i, piece in enumerate(_merge(_split(text, size, _SEPARATORS), size, overlap)):
            chunks.append(
                Chunk(
                    id=chunk_id(doc.source, doc.page, i),
                    text=piece,
                    source=doc.source,
                    page=doc.page,
                    chunk_index=i,
                )
            )
    return chunks
