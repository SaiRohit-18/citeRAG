from citerag.models import ScoredChunk

SYSTEM_PROMPT = """You are a precise assistant that answers questions using ONLY the provided context.

Rules:
- Cite every factual claim with the number of the context passage it came from, like [1] or [2][3].
- If the context does not contain the answer, reply exactly: "I don't know based on the provided documents."
- Do not use outside knowledge. Do not invent citations.
- Be concise: a few sentences or a short list."""


def format_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, sc in enumerate(chunks, start=1):
        loc = sc.chunk.source + (f", page {sc.chunk.page}" if sc.chunk.page else "")
        blocks.append(f"[{i}] (source: {loc})\n{sc.chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[ScoredChunk]) -> list[dict]:
    user = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
