from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    doc_id: str = Field(..., examples=["MSA-2026-0417"])
    text: str = Field(..., min_length=1)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int
    total_chunks: int


class AuditRequest(BaseModel):
    doc_id: str
    query: str = Field(default="full regulatory compliance audit")


class GroundingResult(BaseModel):
    score: float
    passed: bool
    threshold: float
    claims: list[dict]


class AuditResponse(BaseModel):
    doc_id: str
    query: str
    report: str
    findings: list[dict]
    clauses: dict
    evidence: list[dict]
    grounding: GroundingResult
    trace: list[str]
    latency_ms: float


class MetricsResponse(BaseModel):
    documents_ingested: int
    chunks_indexed: int
    audits_completed: int
    avg_latency_ms: float
    avg_grounding_score: float
