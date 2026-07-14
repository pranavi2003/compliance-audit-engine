"""Vector stores behind one interface: in-memory (default) or Pinecone."""
from abc import ABC, abstractmethod

import numpy as np

from compliance_engine.retrieval.chunker import Chunk


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def query(self, vector: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def count(self) -> int: ...


class InMemoryVectorStore(VectorStore):
    """Cosine-similarity store. Fine for demos/tests and CI."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self._chunks.extend(chunks)
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def query(self, vector: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if self._matrix is None or not len(self._chunks):
            return []
        sims = self._matrix @ vector
        order = np.argsort(-sims)[:top_k]
        return [(self._chunks[i], float(sims[i])) for i in order]

    def count(self) -> int:
        return len(self._chunks)


class PineconeVectorStore(VectorStore):
    """Production store. Requires PINECONE_API_KEY; index must match embedding dim."""

    def __init__(self, index_name: str, dim: int):
        from pinecone import Pinecone  # lazy import: optional dependency
        self._pc = Pinecone()
        self._index = self._pc.Index(index_name)
        self._dim = dim

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        payload = [
            {"id": c.chunk_id, "values": v.tolist(),
             "metadata": {"doc_id": c.doc_id, "text": c.text}}
            for c, v in zip(chunks, vectors)
        ]
        self._index.upsert(vectors=payload)

    def query(self, vector: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        res = self._index.query(vector=vector.tolist(), top_k=top_k, include_metadata=True)
        out = []
        for match in res["matches"]:
            md = match.get("metadata", {})
            out.append((Chunk(match["id"], md.get("doc_id", ""), md.get("text", ""), 0),
                        float(match["score"])))
        return out

    def count(self) -> int:
        return int(self._index.describe_index_stats()["total_vector_count"])
