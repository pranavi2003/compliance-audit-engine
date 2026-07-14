import numpy as np

from compliance_engine.retrieval.embeddings import HashingEmbedder
from compliance_engine.retrieval.pipeline import RetrievalPipeline
from compliance_engine.retrieval.vector_store import InMemoryVectorStore


def test_embeddings_are_normalized_and_deterministic():
    emb = HashingEmbedder(dim=128)
    v1, v2 = emb.embed("audit rights clause"), emb.embed("audit rights clause")
    assert np.allclose(v1, v2)
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5


def test_pipeline_retrieves_relevant_chunk():
    pipe = RetrievalPipeline(store=InMemoryVectorStore())
    pipe.ingest("docA", "This agreement is governed by the laws of New York. "
                        "Vendor maintains an AML and KYC program.")
    pipe.ingest("docB", "The parties will meet quarterly to discuss marketing strategy "
                        "and brand guidelines for the campaign.")
    results = pipe.retrieve("AML KYC anti-money laundering program")
    assert results, "expected at least one result"
    assert results[0][0].doc_id == "docA"


def test_reranker_orders_by_relevance():
    pipe = RetrievalPipeline(store=InMemoryVectorStore())
    pipe.ingest("d1", "Confidentiality obligations survive termination of the agreement.")
    pipe.ingest("d2", "Liability shall not exceed the fees paid in the preceding twelve months.")
    results = pipe.retrieve("limitation of liability cap fees")
    assert results[0][0].doc_id == "d2"
