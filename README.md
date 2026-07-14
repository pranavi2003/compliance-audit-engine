# Autonomous GenAI Compliance & Audit Engine

A multi-agent GenAI framework that extracts and synthesizes regulatory data from contracts, with a custom retrieval + LLM-reranking pipeline and a factual-grounding verifier, exposed as a FastAPI microservice.

Runs fully offline out of the box (deterministic mock LLM + in-memory vector store), and upgrades to GPT-4, AWS Bedrock (Llama 3), and Pinecone by flipping environment variables — no code changes.

## Architecture

```
                        ┌──────────────────────────────────────────────┐
                        │              FastAPI Service                 │
                        │   /ingest   /audit   /metrics   /health      │
                        └───────────────┬──────────────────────────────┘
                                        │
                          ┌─────────────▼──────────────┐
                          │      AuditOrchestrator     │  (sequential agent DAG
                          │                            │   + grounding gate with
                          └─────────────┬──────────────┘   one self-correction retry)
             ┌──────────────────────────┼───────────────────────────────┐
             │                          │                               │
   ┌─────────▼─────────┐   ┌────────────▼────────────┐   ┌──────────────▼─────────────┐
   │ Retrieval Pipeline │   │      Agent Chain        │   │    Grounding Verifier      │
   │ chunk → embed →    │   │ Extraction → Compliance │   │ claim-level evidence check │
   │ vector search →    │   │ → Synthesis (citations) │   │ score + pass/fail gate     │
   │ LLM rerank         │   │                         │   │                            │
   └─────────┬─────────┘   └─────────────────────────┘   └────────────────────────────┘
             │
   ┌─────────▼──────────────────────────────┐
   │ Pluggable backends (env-driven)        │
   │ LLM: mock | OpenAI GPT-4 | Bedrock     │
   │ Vectors: in-memory | Pinecone          │
   └────────────────────────────────────────┘
```

**Agents** (each a stateless node over a shared `AuditState`, LangGraph-compatible):

1. **ExtractionAgent** — pulls regulatory clauses (governing law, liability cap, data protection, audit rights, AML/KYC, sanctions, termination, confidentiality) from retrieved evidence.
2. **ComplianceAgent** — evaluates clauses against a rulebook and emits severity-ranked findings with evidence chunk IDs.
3. **SynthesisAgent** — composes the audit report with inline `[doc#chunk]` citations.
4. **GroundingVerifier** — checks every claim in the report against retrieved evidence, computes a grounding score, and gates the response. Failed reports trigger one self-correction pass before being flagged for human review.

## Quick start

```bash
git clone <your-repo-url> && cd compliance-audit-engine
pip install -r requirements-dev.txt

make data     # generate 25 synthetic financial-services contracts
make test     # run the full test suite with coverage
make demo     # end-to-end CLI demo: ingest → audit → grounded report
make run      # start the API on http://localhost:8000 (docs at /docs)
```

Or with Docker:

```bash
cp .env.example .env
docker compose up --build
```

## API

| Method | Path       | Description                                            |
|--------|------------|--------------------------------------------------------|
| GET    | `/health`  | Service status + active providers                      |
| POST   | `/ingest`  | Chunk, embed, and index a contract                     |
| POST   | `/audit`   | Run the full multi-agent audit, return grounded report |
| GET    | `/metrics` | Docs ingested, audits run, avg latency, avg grounding  |

Example:

```bash
curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' \
  -d '{"doc_id": "MSA-2026-0417", "text": "This Agreement shall be governed by the laws of New York. Each party shall comply with the GDPR..."}'

curl -X POST localhost:8000/audit -H 'Content-Type: application/json' \
  -d '{"doc_id": "MSA-2026-0417", "query": "data protection and audit rights compliance"}'
```

The audit response includes the report, findings, extracted clauses, evidence chunks with scores, the agent execution trace, grounding score/claims, and latency in ms.

## Switching to production providers

Everything is behind interfaces (`LLMProvider`, `VectorStore`); switch via `.env`:

| Capability   | Offline default        | Production                              | Enable with                                   |
|--------------|------------------------|------------------------------------------|-----------------------------------------------|
| LLM          | Deterministic mock     | GPT-4 (`openai`) / Llama 3 on Bedrock    | `CAE_LLM_PROVIDER` + API key / AWS creds      |
| Embeddings   | N-gram hashing (256d)  | Titan / OpenAI embeddings (drop-in)      | swap `HashingEmbedder` in `pipeline.py`       |
| Vector store | In-memory cosine       | Pinecone                                 | `CAE_VECTOR_STORE=pinecone` + `PINECONE_API_KEY` |
| Orchestration| Native agent DAG       | LangChain / LangGraph nodes              | wrap agents as graph nodes (same interface)   |

Uncomment the matching lines in `requirements.txt` and `pip install` them.

## Project layout

```
src/compliance_engine/
  config.py             # env-driven settings (pydantic-settings)
  orchestrator.py       # multi-agent DAG + grounding gate + self-correction
  llm/                  # LLMProvider interface, mock, OpenAI, Bedrock, factory
  retrieval/            # chunker, embeddings, vector stores, LLM reranker, pipeline
  agents/               # extraction, compliance, synthesis, grounding verifier
  api/                  # FastAPI app + pydantic schemas
scripts/                # synthetic contract generator, end-to-end demo
tests/                  # unit + integration tests (pytest, TestClient)
.github/workflows/ci.yml# lint + tests on every push/PR
```

## Design notes

- **Why a grounding gate?** In compliance, an ungrounded sentence is worse than no sentence. Every report line is scored against retrieved evidence; sub-threshold reports are regenerated once, then flagged rather than served.
- **Why provider interfaces instead of hard-coding LangChain/Pinecone?** The domain logic stays testable in CI with zero credentials, and vendor swaps are config changes, not rewrites.
- **Scaling path:** the API is stateless per-request (state lives in the vector store), so it scales horizontally behind a load balancer; the in-memory store is replaced by Pinecone for shared state across replicas.

## License

MIT
