# Architecture

## System boundaries
- Ingestion adapters validate source records and preserve stable source identifiers.
- Domain logic in `core.py` is deterministic and independent of cloud credentials.
- FastAPI exposes a small transport boundary; production deployments should add authentication, rate limiting, and dependency readiness checks.
- Optional integrations for Python FastAPI Databricks Spark Delta Lake Qdrant LangGraph RAG MLflow DeepEval Ragas Kubernetes belong in separately tested adapters.

## Production extension plan
1. Add source-specific ingestion connectors and schema versioning.
2. Persist operational state in a managed database/object store.
3. Add retries, idempotency keys, dead-letter queues, and checkpointing.
4. Integrate observability with structured logs, OpenTelemetry traces, and service-level indicators.
5. Add workload identity, secrets management, network restrictions, and deployment-specific IaC.
6. Load test and validate against governed representative data before making production claims.
