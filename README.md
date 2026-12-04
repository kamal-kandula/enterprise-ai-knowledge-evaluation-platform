# Enterprise AI Knowledge & Evaluation Platform

A local, persistent retrieval-augmented knowledge service with document chunking, dense embeddings, BM25 + dense hybrid retrieval, source-aware results, and citation-grounded answer generation.

## Capabilities

- Validates document IDs and text, preserving source and version metadata.
- Splits documents into overlapping chunks with word offsets.
- Generates dense embeddings with a configurable Sentence Transformers model.
- Persists chunks and embeddings in SQLite so the index survives process restarts.
- Combines BM25 and dense rankings using reciprocal-rank fusion (RRF).
- Exposes ingestion, search, and answer generation through FastAPI.
- Returns source, version, document ID, and chunk ID so answers can be traced to indexed evidence.
- Retains a deterministic BM25 baseline and Precision@K, Recall@K, and MRR helpers for evaluation.

The SQLite vector store is intended for a single-node portfolio deployment. It is not a distributed vector database and does not claim enterprise-scale throughput or multi-tenant access-control enforcement.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev,semantic,llm]"
```

The embedding model downloads on first use. Set an alternative model with `EMBEDDING_MODEL`. By default the service uses `sentence-transformers/all-MiniLM-L6-v2`.

## Run the API

```bash
uvicorn enterprise_ai_knowledge_evaluation_platform.api:app --reload
```

Open `http://127.0.0.1:8000/docs`.

### Ingest documents

`POST /ingest`

```json
{
  "records": [
    {
      "doc_id": "policy-2026",
      "source": "policies/remote-work.md",
      "version": "2026-01",
      "text": "Remote work requires manager approval. Requests must be submitted through the HR portal."
    }
  ],
  "chunk_size": 120,
  "overlap": 20
}
```

### Search

`POST /search`

```json
{"query": "How do I request remote work?", "top_k": 5}
```

Each result includes the chunk text, source metadata, BM25 score when available, dense similarity, and fused RRF score.

### Generate a grounded answer

Set `ANTHROPIC_API_KEY` and optionally `ANTHROPIC_MODEL`, then call `POST /answer` with the same request body as `/search`.

The answer prompt restricts generation to retrieved excerpts and asks the model to return exact citation tokens. The API filters returned citations against the retrieved set. This is a citation-integrity guard, not a guarantee that every generated sentence is entailed; answers still require evaluation.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `KNOWLEDGE_DB_PATH` | `data/knowledge.sqlite3` | Persistent SQLite index |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformers model |
| `ANTHROPIC_API_KEY` | unset | Required only for `/answer` |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-5` | Answer generation model |

## Evaluation

The `core.retrieval_metrics` helper computes Precision@K, Recall@K, and MRR from externally supplied relevance labels. These metrics are meaningful only when the query set and relevance judgments are reviewed and versioned alongside the corpus. The sample documents in `data/sample.json` are synthetic demonstration records, not a benchmark.

Offline tests inject a deterministic test encoder and do not download model weights or call external APIs:

```bash
pytest -q
python -m compileall -q src tests
```

## Architecture

- `core.py`: validation, chunking, BM25 baseline, retrieval metrics.
- `semantic.py`: Sentence Transformers adapter, SQLite persistence, dense retrieval, and RRF hybrid ranking.
- `api.py`: FastAPI routes for analysis, ingestion, search, and grounded answer generation.
- `tests/`: deterministic offline tests for chunking, lexical retrieval, persistence, and hybrid ranking.

## Security and operational boundaries

Treat indexed documents and retrieved text as untrusted input. Do not index secrets or sensitive personal data in a public demo. The service currently has no authentication, document-level ACL filtering, distributed storage, background ingestion queue, or production deployment configuration. Run it only in a trusted local environment unless you add those controls.

## License

MIT
