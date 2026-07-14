from compliance_engine.retrieval.chunker import chunk_document


def test_chunker_produces_stable_ids():
    text = "Clause one. " * 100
    chunks = chunk_document("doc1", text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert chunks[0].chunk_id == "doc1#c0"
    assert all(c.doc_id == "doc1" for c in chunks)


def test_chunker_respects_size():
    text = "Sentence with several words in it. " * 60
    chunks = chunk_document("d", text, chunk_size=300, overlap=50)
    assert all(len(c.text) <= 300 + 60 for c in chunks)  # allow one sentence spill


def test_empty_document():
    assert chunk_document("d", "   ") == []
