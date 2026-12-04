# Security and responsible use

- Never commit API keys, credentials, real resumes, customer data, or financial records.
- Use synthetic or properly de-identified data in development.
- Authenticate and authorize every non-public endpoint before deployment.
- Apply TLS, least privilege, secret rotation, network egress controls, and managed identities.
- Treat retrieved documents and LLM output as untrusted; mitigate prompt injection and data exfiltration.
- For URL ingestion, block loopback, private, link-local, and cloud metadata IP ranges after DNS resolution and revalidate redirects.
- For employment use cases, do not score protected attributes or proxies; require human review and fairness audits.
- Risk and churn heuristics are not validated predictive models and must not drive consequential decisions without rigorous validation.
