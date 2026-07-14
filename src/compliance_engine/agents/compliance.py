"""Assesses extracted clauses against the regulatory rulebook and attaches evidence."""
import json

from compliance_engine.agents.base import Agent, AuditState

SYSTEM = (
    "TASK=assess. You are a financial-services compliance officer. Given "
    "extracted CLAUSES, list rule violations as a JSON list of "
    '{"rule": str, "severity": "low|medium|high", "finding": str}.'
)


class ComplianceAgent(Agent):
    name = "compliance"

    def run(self, state: AuditState) -> AuditState:
        raw = self.llm.complete(SYSTEM, "CLAUSES:" + json.dumps(state.clauses))
        try:
            findings = json.loads(raw)
        except json.JSONDecodeError:
            findings = []
        # Attach citation candidates (chunk ids) so synthesis can cite evidence.
        chunk_ids = [chunk.chunk_id for chunk, _ in state.evidence]
        for f in findings:
            f["evidence"] = chunk_ids[:2]
        state.findings = findings
        return state
