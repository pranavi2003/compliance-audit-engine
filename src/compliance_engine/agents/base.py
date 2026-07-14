"""Minimal agent contract: each agent transforms a shared AuditState in place.

This mirrors a LangChain/LangGraph node graph without the dependency; a thin
adapter can register each agent as a LangGraph node unchanged.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from compliance_engine.llm.base import LLMProvider


@dataclass
class AuditState:
    doc_id: str
    query: str
    evidence: list = field(default_factory=list)        # list[(Chunk, score)]
    clauses: dict = field(default_factory=dict)          # extracted clause -> value
    findings: list = field(default_factory=list)         # list[dict]
    report: str = ""
    grounding: dict = field(default_factory=dict)        # verifier output
    trace: list = field(default_factory=list)            # agent execution log


class Agent(ABC):
    name = "agent"

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    @abstractmethod
    def run(self, state: AuditState) -> AuditState: ...

    def __call__(self, state: AuditState) -> AuditState:
        state = self.run(state)
        state.trace.append(self.name)
        return state
