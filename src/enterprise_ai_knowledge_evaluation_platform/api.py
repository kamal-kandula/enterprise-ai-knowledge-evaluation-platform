from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import core

app = FastAPI(
    title="Enterprise AI Knowledge & Evaluation Platform",
    version="1.1.0",
    description="Document chunking, lexical retrieval, and retrieval-quality evaluation.",
)


class AnalyzeRequest(BaseModel):
    records: list[dict[str, Any]]
    query: str = ""
    top_k: int = Field(default=5, ge=1, le=50)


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
