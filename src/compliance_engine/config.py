"""Central configuration. Everything is overridable via env vars (CAE_ prefix)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAE_", env_file=".env", extra="ignore")

    # Providers: "mock" runs fully offline; "openai" / "bedrock" need credentials.
    llm_provider: str = "mock"
    vector_store: str = "memory"  # memory | pinecone

    # Retrieval
    embedding_dim: int = 256
    chunk_size: int = 480          # characters
    chunk_overlap: int = 80
    top_k: int = 6
    rerank_keep: int = 4

    # Grounding
    grounding_threshold: float = 0.65

    # External providers
    openai_model: str = "gpt-4o"
    bedrock_model: str = "meta.llama3-70b-instruct-v1:0"
    pinecone_index: str = "compliance-audit"


@lru_cache
def get_settings() -> Settings:
    return Settings()
