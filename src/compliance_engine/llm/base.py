"""Provider-agnostic LLM interface. Agents depend on this, never on a vendor SDK."""
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        """Return a completion for the given system + user prompt."""
        raise NotImplementedError
