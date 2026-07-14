"""FastAPI microservice for the Compliance & Audit Engine."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from compliance_engine import __version__
from compliance_engine.api.schemas import (
    AuditRequest, AuditResponse, IngestRequest, IngestResponse, MetricsResponse,
)
from compliance_engine.config import get_settings
from compliance_engine.orchestrator import AuditOrchestrator

_metrics = {"audits": 0, "latency_total": 0.0, "grounding_total": 0.0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.orchestrator = AuditOrchestrator()
    yield


app = FastAPI(
    title="Autonomous GenAI Compliance & Audit Engine",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health")
def health():
    s = get_settings()
    return {"status": "ok", "version": __version__,
            "llm_provider": s.llm_provider, "vector_store": s.vector_store}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    orch: AuditOrchestrator = app.state.orchestrator
    n = orch.ingest(req.doc_id, req.text)
    return IngestResponse(doc_id=req.doc_id, chunks_indexed=n,
                          total_chunks=orch.pipeline.store.count())


@app.post("/audit", response_model=AuditResponse)
def audit(req: AuditRequest):
    orch: AuditOrchestrator = app.state.orchestrator
    if req.doc_id not in orch.pipeline.doc_ids:
        raise HTTPException(404, f"Document '{req.doc_id}' has not been ingested.")
    result = orch.audit(req.doc_id, req.query)
    _metrics["audits"] += 1
    _metrics["latency_total"] += result["latency_ms"]
    _metrics["grounding_total"] += result["grounding"]["score"]
    return AuditResponse(**result)


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    orch: AuditOrchestrator = app.state.orchestrator
    n = _metrics["audits"] or 1
    return MetricsResponse(
        documents_ingested=len(orch.pipeline.doc_ids),
        chunks_indexed=orch.pipeline.store.count(),
        audits_completed=_metrics["audits"],
        avg_latency_ms=round(_metrics["latency_total"] / n, 2),
        avg_grounding_score=round(_metrics["grounding_total"] / n, 4),
    )
