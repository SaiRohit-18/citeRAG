from fastapi.testclient import TestClient

from citerag.api import app
from citerag.pipeline import extract_citations
from tests.conftest import FakeLLM


def test_query_returns_answer_with_valid_citations_only(pipeline):
    resp = pipeline.query("How many days of annual leave do I get?")
    assert "24 days" in resp.answer
    # [99] is out of range and must be dropped; [1] and [2] are kept in order of use
    assert [c.ref for c in resp.citations] == [1, 2]
    assert resp.latency_ms["total"] >= 0


def test_prompt_contains_numbered_context(pipeline):
    pipeline.query("annual leave")
    user_msg = pipeline.llm.calls[-1][1]["content"]
    assert "[1] (source:" in user_msg
    assert "Question: annual leave" in user_msg


def test_extract_citations_dedupes(pipeline):
    chunks = pipeline.retriever.retrieve("leave", top_k=3)
    cites = extract_citations("A [2]. B [2][1].", chunks)
    assert [c.ref for c in cites] == [2, 1]


def test_no_chunks_means_no_llm_call(pipeline):
    pipeline.retriever.store.reset()
    pipeline.retriever.refresh_keyword_index()
    pipeline.llm = FakeLLM()
    resp = pipeline.query("anything at all", mode="bm25")
    assert resp.answer.startswith("I don't know")
    assert pipeline.llm.calls == []


def _client(pipeline):
    app.state.pipeline = pipeline
    return TestClient(app)


def test_api_health_and_query(pipeline):
    with _client(pipeline) as client:
        assert client.get("/health").json()["chunks"] > 0
        r = client.post("/query", json={"question": "What is the hotel limit in Bengaluru?", "mode": "hybrid"})
        assert r.status_code == 200
        body = r.json()
        assert body["mode"] == "hybrid" and body["citations"]


def test_api_rejects_bad_input(pipeline):
    with _client(pipeline) as client:
        assert client.post("/query", json={"question": "hi"}).status_code == 422
        assert client.post("/query", json={"question": "valid question", "mode": "nope"}).status_code == 422


def test_api_ingest_upload(pipeline):
    with _client(pipeline) as client:
        files = [("files", ("new_policy.txt", b"The office gym is open from 6am to 10pm.", "text/plain"))]
        r = client.post("/ingest", files=files)
        assert r.status_code == 200 and r.json() == {"files": 1, "chunks": 1}

        bad = [("files", ("virus.exe", b"x", "application/octet-stream"))]
        assert client.post("/ingest", files=bad).status_code == 400


def test_api_returns_502_when_llm_fails(pipeline):
    class BrokenLLM:
        def complete(self, messages):
            raise TimeoutError("provider down")

    pipeline.llm = BrokenLLM()
    with _client(pipeline) as client:
        assert client.post("/query", json={"question": "annual leave days"}).status_code == 502
