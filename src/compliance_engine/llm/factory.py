from compliance_engine.config import get_settings
from compliance_engine.llm.base import LLMProvider
from compliance_engine.llm.mock import MockLLM


def get_llm() -> LLMProvider:
    s = get_settings()
    if s.llm_provider == "openai":
        from compliance_engine.llm.openai_provider import OpenAIProvider
        return OpenAIProvider(s.openai_model)
    if s.llm_provider == "bedrock":
        from compliance_engine.llm.bedrock_provider import BedrockProvider
        return BedrockProvider(s.bedrock_model)
    return MockLLM()
