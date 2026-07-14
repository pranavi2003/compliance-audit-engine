"""Ingest -> embed -> store -> retrieve -> rerank."""
from compliance_engine.config import get_settings
from compliance_engine.llm.factory import get_llm
from compliance_engine.retrieval.chunker import Chunk, chunk_document
from compliance_engine.retrieval.embeddings import HashingEmbedder
from compliance_engine.retrieval.reranker import LLMReranker
from compliance_engine.retrieval.vector_store import InMemoryVectorStore, VectorStore


def _make_store(settings) -> VectorStore:
    if settings.vector_store == "pinecone":
        from compliance_engine.retrieval.vector_store import PineconeVectorStore
        return PineconeVectorStore(settings.pinecone_index, settings.embedding_dim)
    return InMemoryVectorStore()


class RetrievalPipeline:
    def __init__(self, store: VectorStore | None = None):
        self.settings = get_settings()
        self.embedder = HashingEmbedder(self.settings.embedding_dim)
        self.store = store or _make_store(self.settings)
        self.reranker = LLMReranker(get_llm())
        self.doc_ids: set[str] = set()

    def ingest(self, doc_id: str, text: str) -> int:
        chunks = chunk_document(doc_id, text, self.settings.chunk_size, self.settings.chunk_overlap)
        vectors = self.embedder.embed_batch([c.text for c in chunks])
        self.store.upsert(chunks, vectors)
        self.doc_ids.add(doc_id)
        return len(chunks)

    def retrieve(self, query: str) -> list[tuple[Chunk, float]]:
        qvec = self.embedder.embed(query)
        candidates = self.store.query(qvec, self.settings.top_k)
        return self.reranker.rerank(query, candidates, self.settings.rerank_keep)
