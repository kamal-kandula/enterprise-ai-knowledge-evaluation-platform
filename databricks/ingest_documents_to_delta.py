"""Databricks batch ingestion: chunk source documents and persist them as Delta rows.

Input JSON records contain doc_id, source, version, and text. The resulting
Delta table is a durable Bronze/Silver-style ingestion artifact; API indexing
into Qdrant is a separate step.
"""
from __future__ import annotations

import os
from pyspark.sql import SparkSession, functions as F, types as T

INPUT_PATH = os.environ["DOCUMENT_INPUT_PATH"]
OUTPUT_PATH = os.environ["DOCUMENT_DELTA_PATH"]
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "120"))
OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "20"))

chunk_schema = T.ArrayType(T.StructType([
    T.StructField("chunk_id", T.StringType(), False),
    T.StructField("start_word", T.IntegerType(), False),
    T.StructField("end_word", T.IntegerType(), False),
    T.StructField("chunk_text", T.StringType(), False),
]))


@F.udf(returnType=chunk_schema)
def split_document(doc_id: str, text: str):
    if not doc_id or not text:
        return []
    if CHUNK_SIZE <= 0 or OVERLAP < 0 or OVERLAP >= CHUNK_SIZE:
        raise ValueError("Invalid chunk size/overlap configuration")
    words = text.split()
    step = CHUNK_SIZE - OVERLAP
    result = []
    for index, start in enumerate(range(0, len(words), step)):
        part = words[start:start + CHUNK_SIZE]
        if part:
            result.append({
                "chunk_id": f"{doc_id}:{index}",
                "start_word": start,
                "end_word": start + len(part),
                "chunk_text": " ".join(part),
            })
    return result


def main():
    spark = SparkSession.builder.appName("enterprise-knowledge-delta-ingestion").getOrCreate()
    documents = spark.read.json(INPUT_PATH)
    required = {"doc_id", "source", "version", "text"}
    missing = required - set(documents.columns)
    if missing:
        raise ValueError(f"Missing required document fields: {sorted(missing)}")
    chunks = (
        documents.select("doc_id", "source", "version", "text")
        .withColumn("chunk", F.explode(split_document("doc_id", "text")))
        .select(
            F.col("chunk.chunk_id").alias("chunk_id"),
            "doc_id", "source", "version",
            F.col("chunk.start_word").alias("start_word"),
            F.col("chunk.end_word").alias("end_word"),
            F.col("chunk.chunk_text").alias("text"),
            F.current_timestamp().alias("ingested_at"),
        )
    )
    chunks.write.format("delta").mode("append").save(OUTPUT_PATH)
    spark.stop()


if __name__ == "__main__":
    main()
