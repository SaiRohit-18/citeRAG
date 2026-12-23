"""Application settings, loaded from environment variables or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="CITERAG_", extra="ignore")

    # --- LLM (any OpenAI-compatible API: OpenAI, Groq, Together, Ollama, vLLM...) ---
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 600

    # --- Embeddings & reranking (run locally, no API cost) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Vector store ---
    qdrant_url: str | None = None  # e.g. http://qdrant:6333; if unset, uses local on-disk mode
    qdrant_path: str = "./qdrant_data"
    collection: str = "citerag"

    # --- Chunking ---
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120

    # --- Retrieval ---
    candidate_k: int = 20  # candidates pulled from each retriever before fusion
    top_k: int = 5  # chunks passed to the LLM
    rrf_k: int = 60  # reciprocal rank fusion constant
    use_reranker: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
