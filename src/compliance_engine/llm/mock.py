"""Deterministic offline provider.

Emulates the *shape* of GPT-4 / Llama 3 responses using rule-based logic so the
entire pipeline (agents, retrieval, grounding, API) runs and is testable with
zero credentials. Swap to OpenAI/Bedrock via CAE_LLM_PROVIDER.
"""
import json
import re

from compliance_engine.llm.base import LLMProvider

CLAUSE_PATTERNS = {
    "governing_law": r"governed by the laws? of ([A-Z][A-Za-z ,]+?)(?:\.|,|;|\n)",
    "liability_cap": r"liability .*?(?:shall not exceed|is limited to) ([^.\n]+)",
    "data_protection": r"\b(GDPR|CCPA|Data Protection Act|data protection)\b",
    "termination_notice": r"terminat\w+ .*?(\d+)\s*(?:calendar\s*)?days",
    "audit_rights": r"\b(right to audit|audit rights|may audit)\b",
    "aml_kyc": r"\b(anti-money laundering|AML|KYC|know your customer)\b",
    "sanctions": r"\b(OFAC|sanctions|embargo)\b",
    "confidentiality": r"\b(confidential(?:ity)?)\b",
}


class MockLLM(LLMProvider):
    name = "mock"

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        if "TASK=extract" in system:
            return self._extract(prompt)
        if "TASK=assess" in system:
            return self._assess(prompt)
        if "TASK=rerank" in system:
            return self._rerank(prompt)
        if "TASK=synthesize" in system:
            return self._synthesize(prompt)
        return "OK"

    # -- extraction: return clause JSON found in the text ------------------
    def _extract(self, prompt: str) -> str:
        found = {}
        for clause, pattern in CLAUSE_PATTERNS.items():
            m = re.search(pattern, prompt, flags=re.IGNORECASE)
            if m:
                found[clause] = (m.group(1) if m.groups() else m.group(0)).strip()
        return json.dumps(found)

    # -- assessment: naive risk rules over extracted clauses ---------------
    def _assess(self, prompt: str) -> str:
        try:
            clauses = json.loads(prompt.split("CLAUSES:", 1)[1])
        except (IndexError, json.JSONDecodeError):
            clauses = {}
        findings = []
        if "data_protection" not in clauses:
            findings.append({"rule": "DP-01", "severity": "high",
                             "finding": "No data protection / GDPR clause identified."})
        if "liability_cap" not in clauses:
            findings.append({"rule": "LI-02", "severity": "medium",
                             "finding": "No limitation of liability clause identified."})
        if "audit_rights" not in clauses:
            findings.append({"rule": "AU-03", "severity": "high",
                             "finding": "Counterparty audit rights are missing."})
        if "aml_kyc" not in clauses:
            findings.append({"rule": "FC-04", "severity": "medium",
                             "finding": "No AML/KYC representation found."})
        if "sanctions" not in clauses:
            findings.append({"rule": "FC-05", "severity": "low",
                             "finding": "No sanctions / OFAC compliance clause found."})
        return json.dumps(findings)

    # -- rerank: score passages by query keyword overlap --------------------
    def _rerank(self, prompt: str) -> str:
        query_line = re.search(r"QUERY:\s*(.+)", prompt)
        query_terms = set(re.findall(r"\w+", (query_line.group(1) if query_line else "").lower()))
        scores = []
        for m in re.finditer(r"\[(\d+)\]\s*(.+?)(?=\n\[\d+\]|\Z)", prompt, flags=re.S):
            idx, passage = int(m.group(1)), m.group(2).lower()
            terms = set(re.findall(r"\w+", passage))
            overlap = len(query_terms & terms) / (len(query_terms) or 1)
            scores.append({"index": idx, "score": round(overlap, 4)})
        return json.dumps(scores)

    # -- synthesis: compose a report from findings + evidence ---------------
    def _synthesize(self, prompt: str) -> str:
        lines = ["COMPLIANCE AUDIT SUMMARY", ""]
        try:
            payload = json.loads(prompt.split("PAYLOAD:", 1)[1])
        except (IndexError, json.JSONDecodeError):
            return "Insufficient data for synthesis."
        for f in payload.get("findings", []):
            ev = f.get("evidence", [])
            cite = " ".join(f"[{e}]" for e in ev) if ev else ""
            lines.append(f"- ({f['severity'].upper()}) {f['rule']}: {f['finding']} {cite}".rstrip())
        clauses = payload.get("clauses", {})
        if clauses:
            lines.append("")
            lines.append("Key clauses identified: " + ", ".join(sorted(clauses)))
        return "\n".join(lines)
