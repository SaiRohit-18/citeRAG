import pytest

from citerag.ingest.chunking import chunk_documents, chunk_id
from citerag.ingest.loaders import load_directory
from citerag.models import Document
from tests.conftest import SAMPLE_DIR


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = chunk_documents([Document(text=text, source="a.md")], size=300, overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)


def test_short_document_is_single_chunk():
    chunks = chunk_documents([Document(text="Hello world.", source="a.md")], size=300, overlap=40)
    assert [c.text for c in chunks] == ["Hello world."]


def test_overlap_carries_context_forward():
    sentences = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_documents([Document(text=sentences, source="a.md")], size=200, overlap=60)
    # the end of each chunk should reappear at the start of the next one
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.text[-20:].split()[-1] in nxt.text[:80]


def test_chunk_ids_are_deterministic_and_unique():
    assert chunk_id("a.md", None, 0) == chunk_id("a.md", None, 0)
    assert chunk_id("a.md", None, 0) != chunk_id("a.md", None, 1)
    assert chunk_id("a.md", 1, 0) != chunk_id("a.md", 2, 0)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_documents([Document(text="x", source="a")], size=100, overlap=100)


def test_load_sample_directory():
    docs = load_directory(SAMPLE_DIR)
    assert {d.source for d in docs} == {
        "leave_policy.md",
        "expense_policy.md",
        "it_security_policy.md",
        "remote_work_policy.md",
    }
