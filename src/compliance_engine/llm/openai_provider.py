"""GPT-4 provider. Activated with CAE_LLM_PROVIDER=openai + OPENAI_API_KEY."""
from compliance_engine.llm.base import LLMProvider


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o"):
        from openai import OpenAI  # lazy import: optional dependency
        self.client = OpenAI()
        self.model = model

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""
