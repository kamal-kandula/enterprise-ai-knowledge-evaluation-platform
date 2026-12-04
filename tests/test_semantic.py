from enterprise_ai_knowledge_evaluation_platform.semantic import HybridKnowledgeBase, SQLiteVectorStore


class TinyEncoder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([
                float("remote" in lowered or "work" in lowered),
                float("expense" in lowered or "receipt" in lowered),
            ])
        return vectors


def test_sqlite_vector_store_persists_and_hybrid_searches(tmp_path):
    store = SQLiteVectorStore(tmp_path / "knowledge.sqlite3")
    knowledge = HybridKnowledgeBase(store, TinyEncoder())
    inserted = knowledge.ingest([
        {
            "doc_id": "remote-policy",
            "source": "remote-work.md",
            "version": "2026-01",
            "text": "Remote work requires manager approval.",
        },
        {
            "doc_id": "expense-policy",
            "source": "expenses.md",
            "version": "2026-01",
            "text": "Expense reimbursement requires itemized receipts.",
        },
    ])

    assert inserted == 2
    results = knowledge.search("remote work approval", top_k=2)

    assert results[0]["doc_id"] == "remote-policy"
    assert results[0]["rrf_score"] > 0
    assert "dense_score" in results[0]
    assert "bm25_score" in results[0]

    reopened = SQLiteVectorStore(tmp_path / "knowledge.sqlite3")
    assert len(reopened.all_chunks()) == 2


def test_ingest_upserts_same_document_chunks(tmp_path):
    knowledge = HybridKnowledgeBase(SQLiteVectorStore(tmp_path / "kb.sqlite3"), TinyEncoder())
    docs = [{"doc_id": "policy", "source": "policy.md", "version": "v1", "text": "Remote work requires approval."}]
    knowledge.ingest(docs)
    docs[0]["version"] = "v2"
    knowledge.ingest(docs)

    rows = knowledge.store.all_chunks()
    assert len(rows) == 1
    assert rows[0]["version"] == "v2"


def test_reingest_removes_stale_chunks_when_document_shrinks(tmp_path):
    knowledge = HybridKnowledgeBase(SQLiteVectorStore(tmp_path / "kb.sqlite3"), TinyEncoder())
    long_text = " ".join(["remote"] * 300)
    knowledge.ingest([{"doc_id": "policy", "source": "policy.md", "version": "v1", "text": long_text}])
    assert len(knowledge.store.all_chunks()) > 1

    knowledge.ingest([{"doc_id": "policy", "source": "policy.md", "version": "v2", "text": "short policy"}])
    rows = knowledge.store.all_chunks()
    assert len(rows) == 1
    assert rows[0]["version"] == "v2"
    assert rows[0]["text"] == "short policy"


def test_qdrant_scroll_reads_all_pages():
    from types import SimpleNamespace
    from enterprise_ai_knowledge_evaluation_platform.semantic import QdrantVectorStore

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    calls = []

    def scroll(**kwargs):
        calls.append(kwargs)
        if kwargs["offset"] is None:
            return ([SimpleNamespace(payload={"chunk_id": "a"}, vector=[1.0])], "cursor-1")
        return ([SimpleNamespace(payload={"chunk_id": "b"}, vector=[0.0, 1.0])], None)

    store.client = SimpleNamespace(scroll=scroll)
    store.collection = "knowledge"

    rows = store.all_chunks()

    assert [row["chunk_id"] for row in rows] == ["a", "b"]
    assert [call["offset"] for call in calls] == [None, "cursor-1"]
