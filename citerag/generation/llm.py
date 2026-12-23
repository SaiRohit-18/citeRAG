"""LLM client for any OpenAI-compatible endpoint (OpenAI, Groq, Together, Ollama, vLLM)."""

from typing import Protocol


class LLM(Protocol):
    def complete(self, messages: list[dict]) -> str: ...


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 600,
    ):
        from openai import OpenAI

        # Ollama and local vLLM servers accept any non-empty key.
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=60, max_retries=2)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (response.choices[0].message.content or "").strip()
