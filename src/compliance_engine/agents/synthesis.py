"""Synthesizes the final audit report with inline chunk citations."""
import json

from compliance_engine.agents.base import Agent, AuditState

SYSTEM = (
    "TASK=synthesize. You are a compliance report writer. Using PAYLOAD "
    "(findings with evidence chunk ids, extracted clauses), write a concise "
    "audit summary. Cite evidence chunk ids in square brackets. Never state "
    "facts not present in the payload."
)


class SynthesisAgent(Agent):
    name = "synthesis"

    def run(self, state: AuditState) -> AuditState:
        payload = {"findings": state.findings, "clauses": state.clauses}
        state.report = self.llm.complete(SYSTEM, "PAYLOAD:" + json.dumps(payload))
        return state
