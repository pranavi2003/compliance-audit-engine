from compliance_engine.orchestrator import AuditOrchestrator
from compliance_engine.retrieval.pipeline import RetrievalPipeline
from compliance_engine.retrieval.vector_store import InMemoryVectorStore

CONTRACT = """This Agreement shall be governed by the laws of the State of New York.
Each party shall comply with the GDPR when processing personal data.
Client shall have the right to audit Vendor's books and records.
Vendor's aggregate liability shall not exceed USD 1,000,000.
Either party may terminate this Agreement upon 30 days prior written notice."""


def make_orch():
    return AuditOrchestrator(RetrievalPipeline(store=InMemoryVectorStore()))


def test_full_audit_flow():
    orch = make_orch()
    orch.ingest("c1", CONTRACT)
    result = orch.audit("c1", "compliance audit")
    assert result["report"]
    assert "extraction" in result["trace"] and "grounding" in result["trace"]
    assert 0.0 <= result["grounding"]["score"] <= 1.0
    assert result["latency_ms"] > 0


def test_extraction_finds_clauses():
    orch = make_orch()
    orch.ingest("c1", CONTRACT)
    result = orch.audit("c1", "governing law data protection audit rights liability")
    clauses = result["clauses"]
    assert "governing_law" in clauses
    assert "data_protection" in clauses


def test_findings_flag_missing_clauses():
    orch = make_orch()
    orch.ingest("bare", "The parties agree to cooperate in good faith on the project.")
    result = orch.audit("bare", "compliance audit")
    rules = {f["rule"] for f in result["findings"]}
    assert "DP-01" in rules  # missing data protection
    assert "AU-03" in rules  # missing audit rights
