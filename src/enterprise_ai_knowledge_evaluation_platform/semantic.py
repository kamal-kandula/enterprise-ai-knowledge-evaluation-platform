from __future__ import annotations

import json
import math
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from .core import BM25Index, chunk_documents


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class SentenceTransformerEncoder:
    """Lazy adapter; install the 'semantic' extra before using this encoder."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Semantic search requires the optional dependencies: "
                "pip install -e '.[semantic]'"
            ) from exc
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, vector)) for vector in vectors]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


class SQLiteVectorStore:
    """Small persistent vector store suitable for a single-node local deployment."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    version TEXT NOT NULL,
                    text TEXT NOT NULL,
                    start_word INTEGER NOT NULL,
                    end_word INTEGER NOT NULL,
                    embedding TEXT NOT NULL
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def upsert(self, chunks: Sequence[Mapping[str, Any]], vectors: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("one embedding is required for every chunk")
        rows = []
        for chunk, vector in zip(chunks, vectors):
            if not vector:
                raise ValueError("embeddings cannot be empty")
            rows.append((
                chunk["chunk_id"], chunk["doc_id"], chunk["source"], str(chunk["version"]),
                chunk["text"], int(chunk["start_word"]), int(chunk["end_word"]),
                json.dumps(list(map(float, vector))),
            ))
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    doc_id=excluded.doc_id, source=excluded.source, version=excluded.version,
                    text=excluded.text, start_word=excluded.start_word,
                    end_word=excluded.end_word, embedding=excluded.embedding
                """,
                rows,
            )
        return len(rows)

    def replace_documents(self, chunks: Sequence[Mapping[str, Any]], vectors: Sequence[Sequence[float]]) -> int:
        """Atomically replace all indexed chunks for each document in this batch.

        This prevents stale chunks remaining searchable when a document shrinks
        or changes its chunk boundaries between ingestion runs.
        """
        if len(chunks) != len(vectors):
            raise ValueError("one embedding is required for every chunk")
        rows = []
        doc_ids = sorted({str(chunk["doc_id"]) for chunk in chunks})
        for chunk, vector in zip(chunks, vectors):
            if not vector:
                raise ValueError("embeddings cannot be empty")
            rows.append((
                chunk["chunk_id"], chunk["doc_id"], chunk["source"], str(chunk["version"]),
                chunk["text"], int(chunk["start_word"]), int(chunk["end_word"]),
                json.dumps(list(map(float, vector))),
            ))
        with self._connect() as connection:
            connection.execute("BEGIN")
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                connection.execute(f"DELETE FROM chunks WHERE doc_id IN ({placeholders})", doc_ids)
            connection.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        return len(rows)

    def all_chunks(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall()
        return [
            {
                "chunk_id": row["chunk_id"], "doc_id": row["doc_id"], "source": row["source"],
                "version": row["version"], "text": row["text"],
                "start_word": row["start_word"], "end_word": row["end_word"],
                "embedding": json.loads(row["embedding"]),
            }
            for row in rows
        ]

    def search(self, query_vector: Sequence[float], top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        ranked = []
        for chunk in self.all_chunks():
            score = _cosine(query_vector, chunk.pop("embedding"))
            if score > 0:
                ranked.append({**chunk, "dense_score": round(score, 6)})
        return sorted(ranked, key=lambda row: (-row["dense_score"], row["chunk_id"]))[:top_k]


class HybridKnowledgeBase:
    """Hybrid BM25 + dense retrieval with persistent SQLite-backed embeddings."""

    def __init__(self, store: SQLiteVectorStore, encoder: Encoder, rrf_k: int = 60):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.store, self.encoder, self.rrf_k = store, encoder, rrf_k

    def ingest(self, documents: Sequence[Mapping[str, Any]], chunk_size: int = 120, overlap: int = 20) -> int:
        chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
        vectors = self.encoder.encode([chunk["text"] for chunk in chunks])
        return self.store.replace_documents(chunks, vectors)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        chunks = self.store.all_chunks()
        if not chunks:
            return []
        query_vector = self.encoder.encode([query])[0]
        dense = self.store.search(query_vector, top_k=max(top_k * 3, top_k))
        lexical_docs = [{key: value for key, value in chunk.items() if key != "embedding"} for chunk in chunks]
        lexical = BM25Index(lexical_docs).search(query, top_k=max(top_k * 3, top_k))
        fused: dict[str, dict[str, Any]] = {}
        for rank, item in enumerate(dense, start=1):
            row = fused.setdefault(item["chunk_id"], {key: value for key, value in item.items() if key != "dense_score"})
            row["dense_score"] = item["dense_score"]
            row["rrf_score"] = row.get("rrf_score", 0.0) + 1 / (self.rrf_k + rank)
        for rank, item in enumerate(lexical, start=1):
            row = fused.setdefault(item["chunk_id"], {key: value for key, value in item.items() if key != "score"})
            row["bm25_score"] = item["score"]
            row["rrf_score"] = row.get("rrf_score", 0.0) + 1 / (self.rrf_k + rank)
        return sorted(
            fused.values(),
            key=lambda row: (-row["rrf_score"], row["chunk_id"]),
        )[:top_k]


class QdrantVectorStore:
    """Qdrant-backed persistent vector store for a managed or local Qdrant instance."""

    def __init__(
        self,
        collection: str,
        vector_size: int,
        url: str | None = None,
        api_key: str | None = None,
        local_path: str | None = None,
    ):
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise RuntimeError("Qdrant support requires pip install -e '.[qdrant]'") from exc
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")
        self.models = models
        self.client = (
            QdrantClient(url=url, api_key=api_key)
            if url else QdrantClient(path=local_path or "data/qdrant")
        )
        self.collection = collection
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=vector_size, distance=models.Distance.COSINE
                ),
            )

    def replace_documents(
        self, chunks: Sequence[Mapping[str, Any]], vectors: Sequence[Sequence[float]]
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("one embedding is required for every chunk")
        doc_ids = sorted({str(chunk["doc_id"]) for chunk in chunks})
        if doc_ids:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self.models.FilterSelector(
                    filter=self.models.Filter(
                        must=[self.models.FieldCondition(
                            key="doc_id", match=self.models.MatchAny(any=doc_ids)
                        )]
                    )
                ),
                wait=True,
            )
        points = []
        for chunk, vector in zip(chunks, vectors):
            if not vector:
                raise ValueError("embeddings cannot be empty")
            points.append(self.models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, str(chunk["chunk_id"]))),
                vector=list(map(float, vector)),
                payload={
                    "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"],
                    "source": chunk["source"], "version": str(chunk["version"]),
                    "text": chunk["text"], "start_word": int(chunk["start_word"]),
                    "end_word": int(chunk["end_word"]),
                },
            ))
        if points:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def all_chunks(self) -> list[dict[str, Any]]:
        # Qdrant scroll is paginated. Fetch every page so lexical retrieval and
        # rebuilds do not silently omit chunks once a collection exceeds 10k.
        rows: list[dict[str, Any]] = []
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            rows.extend(
                {**(point.payload or {}), "embedding": point.vector or []}
                for point in points
            )
            if next_offset is None:
                break
            offset = next_offset
        return rows

    def search(self, query_vector: Sequence[float], top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        response = self.client.query_points(
            collection_name=self.collection,
            query=list(map(float, query_vector)),
            limit=top_k,
            with_payload=True,
        )
        return [
            {**(point.payload or {}), "dense_score": round(float(point.score), 6)}
            for point in response.points
        ]
