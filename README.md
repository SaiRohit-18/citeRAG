# 📚 CiteRAG: Hybrid-Search RAG with Cited Answers and Built-in Evaluation

[![CI](https://github.com/SaiRohit-18/citerag/actions/workflows/ci.yml/badge.svg)](https://github.com/SaiRohit-18/citerag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A production-style Retrieval-Augmented Generation service that answers questions over your documents, **cites the exact passage behind every claim**, and **measures its own retrieval quality**, so changes are judged by numbers rather than vibes.

> **Live demo:** _[add link after deploying]_ · **Demo video:** _[add link]_

<!-- Add a screenshot or GIF of the Streamlit UI here: ![demo](docs/demo.gif) -->
![CiteRAG demo](docs/demo.png)
---

## Why this project

Most RAG demos embed some text, call an LLM, and stop. In production the hard parts are different:

- **Pure vector search misses exact terms** like policy codes ("FIN-210"), numbers and acronyms.
- **Answers without sources can't be trusted** or checked.
- **Without an eval set, nobody knows** whether a change (new chunk size, new model, adding a reranker) made things better or worse.

CiteRAG tackles all three.

## Features

- **Hybrid retrieval**: dense embeddings (BGE) + BM25 keyword search, merged with **Reciprocal Rank Fusion**
- **Cross-encoder reranking**: re-scores the top 20 candidates for precision
- **Grounded answers with citations**: numbered `[n]` citations mapped back to source file and page; invalid citations are dropped, and the model says "I don't know" when the context lacks the answer
- **Evaluation harness**: Hit@1, Hit@k and MRR at the *chunk* level across 4 retrieval strategies, plus optional **LLM-as-judge** scoring for faithfulness and correctness
- **Provider-agnostic LLM**: works with any OpenAI-compatible API (OpenAI, Groq, Together) or fully local with **Ollama / vLLM**
- **Production basics**: FastAPI with typed schemas, upload validation, idempotent re-ingestion, per-stage latency tracking, Docker, CI, 29 tests that need no API keys

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / MD / TXT] --> B[Loader] --> C[Recursive chunker<br/>800 chars, 120 overlap]
        C --> D[BGE embeddings]
        D --> E[(Qdrant)]
        C --> F[(BM25 index)]
    end
    subgraph Query
        Q[Question] --> G[Dense search top-20]
        Q --> H[BM25 search top-20]
        G --> I[Reciprocal Rank Fusion]
        H --> I
        I --> J[Cross-encoder rerank -> top-5]
        J --> K[LLM with citation prompt]
        K --> L[Answer + validated citations]
    end
    E -.-> G
    F -.-> H
```

## Evaluation results

Run on the included sample corpus (4 company policy documents, 20 questions). A hit means the retrieved **chunk** contains the evidence for the answer, not just that it came from the right file.

<!-- Run `make eval` (and optionally `make eval-judge`) and paste the table from eval/results.md here. -->

judge eval results 

```markdown
# Evaluation results (2026-12-24)

- Eval set: `eval/eval_set.jsonl` (20 questions), top_k = 5
- Embeddings: `BAAI/bge-small-en-v1.5` · Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Retrieval

| Mode | Hit@1 | Hit@k | MRR | p50 latency (ms) |
|---|---|---|---|---|
| dense | 0.70 | 1.00 | 0.829 | 69 |
| bm25 | 0.80 | 0.90 | 0.842 | 0 |
| hybrid | 0.85 | 0.95 | 0.900 | 102 |
| hybrid_rerank | 0.95 | 0.95 | 0.950 | 1014 |

## Answer quality (mode = `hybrid_rerank`, judge = `gemini-3.5-flash-lite`)

- Faithfulness (1-5): **5.00**
- Correctness (1-5): **4.80**
- Graded: 20/20

### Low-scoring answers

- **Q:** What does policy FIN-210 say about taking clients out to dinner?
  - **A:** I don't know based on the provided documents.
  - **Judge:** The system answer correctly states it does not know based on the provided documents, as the retrieved context lacks any information about client dinners.

```
**Takeaways:** _[write 2–3 lines after running, e.g. which mode won, what BM25 caught that dense missed, what the reranker's latency cost was]_

## Quickstart

```bash
git clone https://github.com/SaiRohit-18/citerag.git && cd citerag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                    # add your LLM API key (or point to Ollama)

make ingest        # index data/sample (downloads the embedding models on first run)
make serve         # API at http://localhost:8000/docs
make ui            # Streamlit UI at http://localhost:8501 (in a second terminal)
```

Or with Docker (API + Qdrant + UI):

```bash
cp .env.example .env
docker compose up --build
docker compose exec api python -m scripts.ingest data/sample --reset
```

**Free LLM options:** [Groq](https://console.groq.com) has a free tier, and [Ollama](https://ollama.com) runs models locally with no key. Set `CITERAG_LLM_BASE_URL` and `CITERAG_LLM_MODEL` in `.env`.

## API

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Can I carry over unused leave?", "mode": "hybrid_rerank"}'
```

```json
{
  "answer": "Yes. You can carry forward up to 10 unused days, which must be used by 31 March [1].",
  "citations": [{"ref": 1, "source": "leave_policy.md", "page": null, "snippet": "Up to 10 unused days may be carried forward..."}],
  "mode": "hybrid_rerank",
  "latency_ms": {"retrieval": 41.3, "generation": 812.6, "total": 853.9}
}
```

| Endpoint | Description |
|---|---|
| `POST /query` | Ask a question. `mode`: `dense`, `bm25`, `hybrid`, `hybrid_rerank` |
| `POST /ingest` | Upload PDF / MD / TXT files (multipart, 25 MB max each) |
| `GET /health` | Status and number of indexed chunks |

## Evaluate on your own documents

1. Put your files in a folder and run `python -m scripts.ingest path/to/folder --reset`
2. Write `eval/my_eval.jsonl`, one question per line:
   ```json
   {"question": "...", "reference_answer": "...", "relevant_sources": ["file.pdf"], "evidence": "exact phrase from the answer passage"}
   ```
3. Run `python -m scripts.evaluate --eval-set eval/my_eval.jsonl --judge`

## Design decisions

| Decision | Why |
|---|---|
| **RRF instead of weighted score blending** | BM25 scores are unbounded and cosine scores are 0–1; RRF uses only ranks, so there is nothing to normalise or tune. |
| **BM25+ instead of classic BM25** | Classic Okapi IDF drops to zero when a term appears in half the documents, which breaks small uploads. |
| **Retrieve 20, rerank to 5** | Cross-encoders are accurate but slow; running them on a small candidate set keeps latency low. |
| **Chunk-level eval with evidence phrases** | "Right file" is too generous a metric for long documents; it should check that the passage holding the answer was retrieved. |
| **Deterministic chunk IDs (UUIDv5)** | Re-ingesting the same file overwrites rather than duplicates. |
| **Local embeddings and reranker** | No per-query embedding cost; only the final generation call hits a paid API (or none, with Ollama). |

## Project structure

```
citerag/
├── api.py               FastAPI app
├── pipeline.py          ingest -> retrieve -> generate, citation extraction
├── evaluation.py        retrieval metrics + LLM-as-judge
├── ingest/              loaders (PDF/MD/TXT), recursive chunker
├── retrieval/           embeddings, Qdrant store, BM25, RRF, reranker, hybrid retriever
└── generation/          prompts, OpenAI-compatible client
scripts/                 ingest.py, evaluate.py (CLIs)
ui/app.py                Streamlit front end
eval/eval_set.jsonl      20 labelled questions for the sample corpus
data/sample/             sample documents (fictional company)
tests/                   29 tests using fake models (no downloads or API keys)
```

## Roadmap

- [ ] Streaming responses (SSE)
- [ ] Qdrant sparse vectors to replace the in-memory BM25 index at scale
- [ ] Query rewriting for multi-part and follow-up questions
- [ ] Semantic caching for repeated questions
- [ ] Tracing with Langfuse

## License

MIT
