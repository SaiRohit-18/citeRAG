
from citerag.config import get_settings
from citerag.pipeline import build_llm

settings = get_settings()

llm = build_llm(settings)

response = llm.complete([
    {
        "role": "user",
        "content": "Reply with exactly: Gemini connection successful"
    }
])

print("Gemini response:", response)
