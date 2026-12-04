from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return [token.casefold() for token in TOKEN_RE.findall(text)]


def validate_records(records: Any) -> list[str]:
    if not isinstance(records, list):
        return ["records must be a list"]
    errors: list[str] = []
    seen: set[str] = set()
    for i, record in enumerate(records):
        if not isinstance(record, Mapping):
            errors.append(f"record[{i}] must be an object")
            continue
        doc_id, text = record.get("doc_id"), record.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip():
            errors.append(f"record[{i}].doc_id must be a non-empty string")
        elif doc_id in seen:
            errors.append(f"record[{i}].doc_id is duplicated")
        else:
            seen.add(doc_id)
        if not isinstance(text, str) or not text.strip():
            errors.append(f"record[{i}].text must be a non-empty string")
    return errors


def chunk_documents(
    documents: Sequence[Mapping[str, Any]], chunk_size: int = 120, overlap: int = 20
) -> list[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    errors = validate_records(list(documents))
    if errors:
        raise ValueError("; ".join(errors))

    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    for document in documents:
        words = document["text"].split()
        for index, start in enumerate(range(0, len(words), step)):
            part = words[start : start + chunk_size]
            if not part:
                continue
            chunks.append({
                "chunk_id": f"{document['doc_id']}:{index}",
                "doc_id": document["doc_id"],
                "source": document.get("source", document["doc_id"]),
                "version": document.get("version", "1"),
                "text": " ".join(part),
                "start_word": start,
                "end_word": start + len(part),
            })
    return chunks


class BM25Index:
    def __init__(self, documents: Sequence[Mapping[str, Any]], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be between 0 and 1")
        if not documents:
            raise ValueError("at least one document is required")
        self.documents = list(documents)
        self.k1, self.b = k1, b
        self.tokens = [tokenize(str(doc.get("text", ""))) for doc in self.documents]
        if any(not tokens for tokens in self.tokens):
            raise ValueError("documents must contain searchable text")
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / len(self.lengths)
        self.term_frequencies = [Counter(tokens) for tokens in self.tokens]
        document_frequency: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        count = len(self.documents)
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        terms = tokenize(query)
        if not terms:
            return []
        results = []
        for index, frequencies in enumerate(self.term_frequencies):
            score = 0.0
            length = self.lengths[index]
            for term in terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / self.average_length)
                score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / denominator
            if score > 0:
                doc = dict(self.documents[index])
                results.append({**doc, "score": round(score, 6)})
        return sorted(results, key=lambda item: (-item["score"], str(item.get("chunk_id", item.get("doc_id", "")))))[:top_k]


def retrieval_metrics(results: Sequence[Mapping[str, Any]], relevant_ids: set[str], k: int = 5) -> dict[str, float]:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")
    ranked_ids = [str(item.get("doc_id")) for item in results[:k]]
    hits = [doc_id for doc_id in ranked_ids if doc_id in relevant_ids]
    first_rank = next((rank for rank, doc_id in enumerate(ranked_ids, start=1) if doc_id in relevant_ids), None)
    return {
        f"precision@{k}": len(hits) / k,
        f"recall@{k}": len(set(hits)) / len(relevant_ids),
        "mrr": 1.0 / first_rank if first_rank else 0.0,
    }


def analyze(records: list[dict[str, Any]], query: str = "", top_k: int = 5) -> dict[str, Any]:
    errors = validate_records(records)
    if errors:
        raise ValueError("; ".join(errors))
    chunks = chunk_documents(records)
    if not chunks:
        return {"chunks": [], "results": []}
    index = BM25Index(chunks)
    return {"chunks": chunks, "results": index.search(query, top_k) if query.strip() else []}
