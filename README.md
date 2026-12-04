# Enterprise AI Knowledge & Evaluation Platform

A retrieval-augmented knowledge application with document chunking, hybrid BM25 + dense retrieval, persistent vector storage, LangGraph orchestration, Azure OpenAI answer generation, and evaluation hooks for Ragas, DeepEval, and MLflow.

## Implemented

- Validates documents and preserves document ID, source, and version metadata.
- Chunks documents with word offsets and overlap.
- Uses Sentence Transformers to create dense embeddings and BM25 for lexical retrieval; reciprocal-rank fusion combines the rankings.
- Supports local SQLite persistence for a lightweight offline setup and a Qdrant vector-store adapter for local or hosted Qdrant.
- Uses LangGraph to orchestrate retrieval and grounded answer generation through Azure OpenAI.
- Filters citations to exact retrieved document/chunk identifiers and returns retrieved evidence for inspection.
- Includes optional Ragas and DeepEval adapters for faithfulness and answer-relevance evaluation, plus MLflow metric logging.
- Includes an Azure Databricks/PySpark batch ingestion job that chunks source documents and writes versioned rows to Delta Lake.

## Resume-aligned stack

Python, FastAPI, LangGraph, LangChain, RAG, Azure OpenAI, Sentence Transformers, BM25, Qdrant, Databricks, PySpark, Delta Lake, MLflow, DeepEval, Ragas, Docker, Kubernetes.

The local default uses SQLite so the base project is easy to run. Set VECTOR_STORE_BACKEND=qdrant to use Qdrant. Optional dependencies are separated into extras. A Dockerfile and Kubernetes Deployment, Service, and persistent-volume manifest are included; build and publish the image before applying the manifests.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,semantic,agentic]"
```

The default embedding model is sentence-transformers/all-MiniLM-L6-v2 and downloads on first use.

## Run the API

```bash
uvicorn enterprise_ai_knowledge_evaluation_platform.api:app --reload
```

Open http://127.0.0.1:8000/docs.

### Ingest documents

POST /ingest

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

POST /search

```json
{"query": "How do I request remote work?", "top_k": 5}
```

### Generate a grounded answer

Configure Azure OpenAI and choose the vector store:

```bash
export AZURE_OPENAI_ENDPOINT="https://<resource>.openai.azure.com/"
export AZURE_OPENAI_DEPLOYMENT="<chat-deployment>"
export AZURE_OPENAI_API_KEY="..."
export AZURE_OPENAI_API_VERSION="2024-10-21"
export VECTOR_STORE_BACKEND="sqlite" # or qdrant
```

For hosted Qdrant, set QDRANT_URL and QDRANT_API_KEY. For local Qdrant, set QDRANT_LOCAL_PATH. Optionally set QDRANT_COLLECTION.

Call POST /answer with the same body as /search. The LangGraph workflow retrieves evidence, prompts Azure OpenAI with the excerpts, and returns only citation tokens that match retrieved chunks. Citation filtering does not prove semantic entailment; use the evaluation workflow and human review.

## Databricks + Delta ingestion

Install the databricks extra on a compatible Databricks cluster. Configure DOCUMENT_INPUT_PATH and DOCUMENT_DELTA_PATH, then run databricks/ingest_documents_to_delta.py as a Python task. Input JSON documents must include doc_id, source, version, and text. The job writes chunk IDs, word offsets, source metadata, and ingestion timestamps to Delta.

This is a batch ingestion artifact. The API's Qdrant indexing remains a separate ingestion step; no live Databricks workspace or deployed cluster is claimed.

## RAG evaluation

Install the evaluation extra:

```bash
python -m pip install -e ".[evaluation]"
```

The evaluation adapters accept reviewed question/answer/context records and expose Ragas faithfulness/response-relevancy and DeepEval faithfulness/answer-relevancy metrics. Configure the evaluator LLM and embeddings for your environment. Use log_metrics_to_mlflow to track scalar evaluation metrics. No benchmark scores are claimed in this repository until a versioned dataset and run artifacts are checked in.

## Tests

```bash
pytest -q
python -m compileall -q src tests databricks
```

Offline tests use a deterministic fake encoder and do not download model weights or call hosted services.

## Security and operational boundaries

Treat source documents and retrieved text as untrusted input. The current API does not implement authentication, document-level ACL enforcement, multi-tenant isolation, or production secrets management. Do not expose it publicly or index sensitive data without adding those controls. Qdrant hosted deployments require TLS and properly scoped credentials.

## License

MIT
