import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import core
from .semantic import HybridKnowledgeBase, SentenceTransformerEncoder, SQLiteVectorStore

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
    return HybridKnowledgeBase(SQLiteVectorStore(path), SentenceTransformerEncoder(model))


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
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY is required for grounded answer generation")
    try:
        results = _knowledge_base().search(payload.query, payload.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not results:
        return {"answer": "I could not find supporting information in the indexed documents.", "citations": []}
    try:
        import anthropic
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Install the optional 'llm' dependencies to generate answers") from exc

    context = [
        {
            "citation": f"[{row['doc_id']}::{row['chunk_id']}]",
            "source": row["source"],
            "version": row["version"],
            "text": row["text"],
        }
        for row in results
    ]
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
        max_tokens=700,
        system=(
            "Answer only from the supplied document excerpts. If they do not contain the answer, "
            "say so. Never invent policies or facts. Cite every material claim using the exact "
            "citation token supplied with the excerpt. Return JSON with keys answer and citations; "
            "citations must be an array of exact citation tokens."
        ),
        messages=[{
            "role": "user",
            "content": "QUESTION:\n" + payload.query + "\n\nEXCERPTS:\n" + json.dumps(context),
        }],
    )
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="The answer model returned invalid JSON")
    allowed = {item["citation"] for item in context}
    citations = [item for item in result.get("citations", []) if item in allowed]
    return {"answer": str(result.get("answer", "")).strip(), "citations": citations, "retrieved": context}
