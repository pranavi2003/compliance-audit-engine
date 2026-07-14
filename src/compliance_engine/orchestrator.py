"""Multi-agent orchestrator: retrieval -> extraction -> compliance -> synthesis -> grounding.

Sequential DAG with a grounding gate: if verification fails, the report is
regenerated once from findings only (self-correction), then flagged if still
below threshold. Each node is stateless and LangGraph-compatible.
"""
import time
from dataclasses import asdict

from compliance_engine.agents.base import AuditState
from compliance_engine.agents.compliance import ComplianceAgent
from compliance_engine.agents.extraction import ExtractionAgent
from compliance_engine.agents.grounding import GroundingVerifier
from compliance_engine.agents.synthesis import SynthesisAgent
from compliance_engine.llm.factory import get_llm
from compliance_engine.retrieval.pipeline import RetrievalPipeline


class AuditOrchestrator:
    def __init__(self, pipeline: RetrievalPipeline | None = None):
        self.pipeline = pipeline or RetrievalPipeline()
        llm = get_llm()
        self.nodes = [
            ExtractionAgent(llm),
            ComplianceAgent(llm),
            SynthesisAgent(llm),
            GroundingVerifier(llm),
        ]
        self._synthesis = self.nodes[2]
        self._verifier = self.nodes[3]

    def ingest(self, doc_id: str, text: str) -> int:
        return self.pipeline.ingest(doc_id, text)

    def audit(self, doc_id: str, query: str) -> dict:
        t0 = time.perf_counter()
        state = AuditState(doc_id=doc_id, query=query)
        state.evidence = self.pipeline.retrieve(f"{doc_id} {query}")

        for node in self.nodes:
            state = node(state)

        # Self-correction loop: one retry if grounding gate fails.
        if not state.grounding.get("passed", False):
            state = self._synthesis(state)
            state = self._verifier(state)
            state.trace.append("self_correction")

        result = asdict(state)
        result["evidence"] = [
            {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "score": round(s, 4), "text": c.text}
            for c, s in state.evidence
        ]
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result
