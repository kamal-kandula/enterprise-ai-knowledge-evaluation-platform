# Enterprise AI Knowledge & Evaluation Platform

A compact retrieval system for answering questions against versioned internal documents. This repository focuses on the parts that can be evaluated locally: document validation, chunk boundaries, lexical retrieval, source metadata, and retrieval metrics.

## Current implementation

- Validates document IDs and text before indexing.
- Splits documents into word-based chunks with configurable overlap while retaining source, document ID, version, and word offsets.
- Builds a BM25 index and ranks matching chunks with deterministic tie-breaking.
- Reports precision@k, recall@k, and mean reciprocal rank (MRR) when a relevance set is supplied.
- Exposes chunking and retrieval through a FastAPI endpoint.

The retrieval implementation is deliberately dependency-light. The `BM25Index` class is a baseline retriever that can be compared with a vector or hybrid retriever later; it is not described as a semantic embedding search system.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"
pytest -q
uvicorn enterprise_ai_knowledge_evaluation_platform.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the API schema. `POST /analyze` accepts `records`, `query`, and `top_k`. The sample documents are synthetic.

## Example request

```json
{
  "records": [
    {"doc_id": "policy-1", "source": "remote-work.md", "version": "2026-01", "text": "Remote work requires manager approval."}
  ],
  "query": "remote work approval",
  "top_k": 3
}
```

## Evaluation

Use `retrieval_metrics(results, relevant_ids, k)` with a labeled set of relevant document IDs. The metric implementation does not create labels or claim quality from the sample corpus. To make an evaluation meaningful, add a representative query set with human-reviewed relevance judgments and report the corpus and retrieval settings alongside the scores.

## Scope and limitations

A vector database, embedding model, LLM answer generation, access-control filtering, ingestion connectors, persistent index, and production deployment are not implemented. The current API builds an index from the request payload, which is suitable for a small local example but not a persistent enterprise service.

## License

MIT
