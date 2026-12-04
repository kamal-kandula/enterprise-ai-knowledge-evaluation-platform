import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import core
from .semantic import HybridKnowledgeBase, QdrantVectorStore, SentenceTransformerEncoder, SQLiteVectorStore
from .graph import build_rag_graph

app = FastAPI(
    title="Enterprise AI Knowledge & Evaluation Platform",
    version="2.0.0",
    description="Document chunking, persistent hybrid retrieval, grounded answers, and retrieval evaluation.",
)


class AnalyzeRequest(BaseModel):
    records: list[dict[str, Any]]
    query: str = ""
    top_k: int = Field(default=5, ge=1, le=50)


class IngestRequest(BaseModel):
    records: list[dict[str, Any]]
    chunk_size: int = Field(default=120, ge=20, le=1000)
    overlap: int = Field(default=20, ge=0, le=999)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


@lru_cache(maxsize=1)
def _knowledge_base() -> HybridKnowledgeBase:
    path = Path(os.environ.get("KNOWLEDGE_DB_PATH", "data/knowledge.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    encoder = SentenceTransformerEncoder(model)
    backend = os.environ.get("VECTOR_STORE_BACKEND", "sqlite").casefold()
    if backend == "qdrant":
        store = QdrantVectorStore(
            collection=os.environ.get("QDRANT_COLLECTION", "enterprise_knowledge"),
            vector_size=encoder.model.get_sentence_embedding_dimension(),
            url=os.environ.get("QDRANT_URL"),
            api_key=os.environ.get("QDRANT_API_KEY"),
            local_path=os.environ.get("QDRANT_LOCAL_PATH", "data/qdrant"),
        )
    elif backend == "sqlite":
        store = SQLiteVectorStore(path)
    else:
        raise RuntimeError("VECTOR_STORE_BACKEND must be 'sqlite' or 'qdrant'")
    return HybridKnowledgeBase(store, encoder)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "enterprise_ai_knowledge_evaluation_platform"}


@app.post("/analyze")
def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
    errors = core.validate_records(payload.records)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    try:
        return core.analyze(payload.records, payload.query, payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ingest")
def ingest(payload: IngestRequest) -> dict[str, Any]:
    errors = core.validate_records(payload.records)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    if payload.overlap >= payload.chunk_size:
        raise HTTPException(status_code=422, detail="overlap must be smaller than chunk_size")
    try:
        count = _knowledge_base().ingest(
            payload.records, chunk_size=payload.chunk_size, overlap=payload.overlap
        )
        return {"indexed_chunks": count, "storage": os.environ.get("KNOWLEDGE_DB_PATH", "data/knowledge.sqlite3")}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/search")
def search(payload: SearchRequest) -> dict[str, Any]:
    try:
        results = _knowledge_base().search(payload.query, payload.top_k)
        return {"query": payload.query, "results": results}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/answer")
def answer(payload: SearchRequest) -> dict[str, Any]:
    try:
        graph = build_rag_graph(_knowledge_base())
        result = graph.invoke({"question": payload.query, "top_k": payload.top_k})
        return {
            "answer": result.get("answer", ""),
            "citations": result.get("citations", []),
            "retrieved": result.get("retrieved", []),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
