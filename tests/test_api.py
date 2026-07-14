from fastapi.testclient import TestClient

from compliance_engine.api.main import app

CONTRACT = ("This Agreement shall be governed by the laws of England and Wales. "
            "Each party shall comply with the GDPR. Client may audit Vendor's records. "
            "Liability shall not exceed USD 1,000,000.")


def test_api_end_to_end():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"

        r = client.post("/ingest", json={"doc_id": "MSA-1", "text": CONTRACT})
        assert r.status_code == 200
        assert r.json()["chunks_indexed"] >= 1

        r = client.post("/audit", json={"doc_id": "MSA-1", "query": "compliance audit"})
        assert r.status_code == 200
        body = r.json()
        assert body["report"] and body["grounding"]["score"] >= 0

        r = client.post("/audit", json={"doc_id": "missing", "query": "x"})
        assert r.status_code == 404

        r = client.get("/metrics")
        assert r.status_code == 200
        assert r.json()["audits_completed"] == 1
