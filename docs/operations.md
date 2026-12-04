# Operations runbook

- `/health` is a process health endpoint only; add readiness checks for external dependencies.
- Monitor request rate, errors, p50/p95 latency, queue depth, data freshness, and rejected records.
- Use bounded retries with exponential backoff and dead-letter handling.
- Make ingestion idempotent using source identifiers.
- Build immutable container images, scan dependencies, and deploy through separate dev/stage/prod environments.
- Inject secrets at runtime from a managed secret store; never bake credentials into images.
