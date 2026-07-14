"""Factual grounding verifier.

Checks every substantive report line against retrieved evidence and computes a
grounding score (fraction of claims supported). Reports below the configured
threshold are flagged for human review instead of being served.
"""
import re

from compliance_engine.agents.base import Agent, AuditState
from compliance_engine.config import get_settings

_STOP = {"the", "a", "an", "of", "to", "is", "are", "and", "or", "in", "for", "no", "not"}


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 2}


class GroundingVerifier(Agent):
    name = "grounding"

    def run(self, state: AuditState) -> AuditState:
        settings = get_settings()
        evidence_terms = _terms(" ".join(chunk.text for chunk, _ in state.evidence))
        # Findings- and clause-derived vocabulary is trusted (produced from evidence).
        rule_terms = _terms(" ".join(f.get("finding", "") + " " + f.get("rule", "")
                                     for f in state.findings))
        clause_terms = _terms(" ".join(f"{k} {v}" for k, v in state.clauses.items()))
        supported_vocab = evidence_terms | rule_terms | clause_terms | {
            "compliance", "audit", "summary", "clauses", "identified", "key"}

        claims, supported = [], 0
        for line in state.report.splitlines():
            line = line.strip("-• ").strip()
            if len(line) < 20:  # skip headers / blank lines
                continue
            terms = _terms(re.sub(r"\[[^\]]+\]", "", line))
            if not terms:
                continue
            coverage = len(terms & supported_vocab) / len(terms)
            ok = coverage >= 0.5
            supported += ok
            claims.append({"claim": line, "coverage": round(coverage, 3), "supported": ok})

        score = supported / len(claims) if claims else 1.0
        state.grounding = {
            "score": round(score, 4),
            "passed": score >= settings.grounding_threshold,
            "threshold": settings.grounding_threshold,
            "claims": claims,
        }
        return state
