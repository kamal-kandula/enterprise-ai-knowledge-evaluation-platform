from fastapi.testclient import TestClient

from enterprise_ai_knowledge_evaluation_platform import api
from enterprise_ai_knowledge_evaluation_platform.semantic import HybridKnowledgeBase, SQLiteVectorStore


class TinyEncoder:
    def encode(self, texts):
        return [
            [float("remote" in text.casefold()), float("expense" in text.casefold())]
            for text in texts
        ]


def test_health_endpoint():
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_then_search_api_flow(monkeypatch, tmp_path):
    knowledge = HybridKnowledgeBase(SQLiteVectorStore(tmp_path / "api.sqlite3"), TinyEncoder())
    monkeypatch.setattr(api, "_knowledge_base", lambda: knowledge)
    client = TestClient(api.app)

    ingested = client.post("/ingest", json={
        "records": [
            {"doc_id": "remote-policy", "source": "remote.md", "version": "v1",
             "text": "Remote work requires manager approval."},
            {"doc_id": "expense-policy", "source": "expenses.md", "version": "v1",
             "text": "Expense claims require receipts."}
        ]
    })
    assert ingested.status_code == 200
    assert ingested.json()["indexed_chunks"] == 2

    searched = client.post("/search", json={"query": "remote work approval", "top_k": 1})
    assert searched.status_code == 200
    assert searched.json()["results"][0]["doc_id"] == "remote-policy"


def test_ingest_rejects_invalid_chunk_overlap():
    response = TestClient(api.app).post("/ingest", json={
        "records": [{"doc_id": "d1", "text": "A valid document."}],
        "chunk_size": 20,
        "overlap": 20
    })
    assert response.status_code == 422


def test_analyze_rejects_duplicate_document_ids():
    response = TestClient(api.app).post("/analyze", json={
        "records": [
            {"doc_id": "same", "text": "first"},
            {"doc_id": "same", "text": "second"}
        ]
    })
    assert response.status_code == 422
