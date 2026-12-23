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
