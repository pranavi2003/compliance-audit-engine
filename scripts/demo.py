"""End-to-end demo: ingest sample contracts, run audits, print reports + metrics."""
import json
from pathlib import Path

from compliance_engine.orchestrator import AuditOrchestrator

DATA = Path("data/sample_contracts")


def main() -> None:
    orch = AuditOrchestrator()
    files = sorted(DATA.glob("*.txt"))
    if not files:
        raise SystemExit("No contracts found. Run: make data")

    total_chunks = 0
    for f in files:
        total_chunks += orch.ingest(f.stem, f.read_text())
    print(f"Ingested {len(files)} contracts -> {total_chunks} chunks indexed\n")

    for doc_id in [files[0].stem, files[1].stem]:
        result = orch.audit(doc_id, "regulatory compliance audit: data protection, "
                                    "liability, audit rights, AML, sanctions")
        print("=" * 72)
        print(f"DOC: {doc_id} | latency: {result['latency_ms']} ms | "
              f"grounding: {result['grounding']['score']} "
              f"(passed={result['grounding']['passed']}) | agents: {result['trace']}")
        print("-" * 72)
        print(result["report"])
        print("-" * 72)
        print("Findings:", json.dumps(result["findings"], indent=2))
        print()


if __name__ == "__main__":
    main()
