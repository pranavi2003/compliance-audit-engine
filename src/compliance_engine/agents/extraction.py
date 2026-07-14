"""Extracts regulatory clauses from retrieved evidence."""
import json

from compliance_engine.agents.base import Agent, AuditState

SYSTEM = (
    "TASK=extract. You are a contract analyst. Extract regulatory clauses "
    "(governing_law, liability_cap, data_protection, termination_notice, "
    "audit_rights, aml_kyc, sanctions, confidentiality) from the text. "
    "Respond ONLY with a JSON object of clause -> extracted value."
)


class ExtractionAgent(Agent):
    name = "extraction"

    def run(self, state: AuditState) -> AuditState:
        text = "\n".join(chunk.text for chunk, _ in state.evidence)
        raw = self.llm.complete(SYSTEM, text)
        try:
            state.clauses = json.loads(raw)
        except json.JSONDecodeError:
            state.clauses = {}
        return state
