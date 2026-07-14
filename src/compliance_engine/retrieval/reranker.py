"""LLM-based reranker: second-stage scoring of vector-search candidates."""
import json

from compliance_engine.llm.base import LLMProvider
from compliance_engine.retrieval.chunker import Chunk

SYSTEM = (
    "TASK=rerank. You are a compliance retrieval reranker. Score each numbered "
    "passage 0-1 for relevance to QUERY. Respond ONLY with a JSON list of "
    '{"index": int, "score": float}.'
)


class LLMReranker:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def rerank(self, query: str, candidates: list[tuple[Chunk, float]], keep: int) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        passages = "\n".join(f"[{i}] {c.text}" for i, (c, _) in enumerate(candidates))
        raw = self.llm.complete(SYSTEM, f"QUERY: {query}\n\nPASSAGES:\n{passages}")
        try:
            scores = {s["index"]: float(s["score"]) for s in json.loads(raw)}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            scores = {}
        # Blend: 0.6 * rerank score + 0.4 * original vector similarity
        blended = [
            (chunk, 0.6 * scores.get(i, 0.0) + 0.4 * sim)
            for i, (chunk, sim) in enumerate(candidates)
        ]
        blended.sort(key=lambda x: -x[1])
        return blended[:keep]
