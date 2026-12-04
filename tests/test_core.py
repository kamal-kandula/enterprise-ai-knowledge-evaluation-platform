import pytest
from enterprise_ai_knowledge_evaluation_platform import core

DOCS = [
    {"doc_id": "policy", "source": "policy.md", "version": "v2", "text": "Employees may work remotely with manager approval. Remote work requests require approval."},
    {"doc_id": "expenses", "source": "expenses.md", "version": "v1", "text": "Travel expenses require itemized receipts and manager review."},
]


def test_tokenize_normalizes_case_and_punctuation():
    assert core.tokenize("RAG, Search! Don't") == ["rag", "search", "don't"]


def test_chunking_preserves_document_version_and_overlap():
    chunks = core.chunk_documents([{"doc_id": "d1", "text": "one two three four five six", "version": "3"}], chunk_size=4, overlap=2)
    assert chunks[0]["text"] == "one two three four"
    assert chunks[1]["text"] == "three four five six"
    assert chunks[1]["version"] == "3"


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, 5), (5, -1)])
def test_chunking_rejects_invalid_sizes(size, overlap):
    with pytest.raises(ValueError):
        core.chunk_documents([{"doc_id": "d", "text": "a b"}], size, overlap)


def test_bm25_retrieves_relevant_document_first():
    chunks = core.chunk_documents(DOCS)
    results = core.BM25Index(chunks).search("remote work manager approval")
    assert results[0]["doc_id"] == "policy"
    assert results[0]["score"] > 0


def test_search_returns_empty_for_unmatched_query():
    assert core.BM25Index(core.chunk_documents(DOCS)).search("quantum spaceship") == []


def test_search_validates_top_k():
    with pytest.raises(ValueError):
        core.BM25Index(core.chunk_documents(DOCS)).search("policy", 0)


def test_retrieval_metrics_calculate_precision_recall_and_mrr():
    results = [{"doc_id": "noise"}, {"doc_id": "policy"}, {"doc_id": "expenses"}]
    metrics = core.retrieval_metrics(results, {"policy", "expenses"}, k=3)
    assert metrics["precision@3"] == pytest.approx(2 / 3)
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr"] == 0.5


def test_metrics_reject_empty_relevance_set():
    with pytest.raises(ValueError):
        core.retrieval_metrics([], set())


def test_analyze_returns_chunks_and_ranked_results():
    result = core.analyze(DOCS, "manager approval")
    assert result["chunks"]
    assert result["results"][0]["doc_id"] == "policy"


def test_validation_catches_duplicate_ids_and_empty_text():
    errors = core.validate_records([{"doc_id": "x", "text": "ok"}, {"doc_id": "x", "text": " "}])
    assert any("duplicated" in error for error in errors)
    assert any("non-empty string" in error for error in errors)
