# Security Acceptance Gate 1.0 (draft)
- Gitleaks scans available full Git history and the working tree; redaction is mandatory. No raw credential artifacts. A detected real key must be revoked/rotated at its issuer; Git history rewrite requires separate authorization.
- Bandit scans src and scripts at medium/high severity and medium/high confidence; findings are blocking.
- pip-audit scans the resolved runtime image's Python inventory, including transitive dependencies; no ignored CVEs.
- Trivy scans the built application image for HIGH/CRITICAL known vulnerabilities. No blanket ignore of unfixed issues.
- Docker smoke builds the real image, starts authenticated Qdrant and private Redis, tests non-root process, private ports, readiness, read/write/delete access and actual embedding/ingestion/search. Uses a small public model, not a real LLM API key. Local CPU image; GPU deployment needs separate build.
- Prompt regression verifies trusted system-role policy with hostile evidence in a user-role message, for sync and streaming. It is NOT a model-level red-team benchmark; documents can still manipulate model outputs. No automatic tool execution should be granted to generated text. Production cache disabled for generated answers until verified cache semantics are implemented.
- Production refuses remote media URLs (upload instead), disallows web fallback, disables external tracing by default, and requires admin and strong remote Qdrant keys. Production trace opt-in exposes document content to the configured service; use only after review. Provider errors in API logs omit raw exception text.
- CI uses ephemeral random credentials and does not receive repository provider secrets. GitHub alert API access and provider revocation require independent verification. Security scans do not prove absence of vulnerabilities.
- Host bind directories data/ and logs/ need ownership/write access for UID 10001. Keep backups; do not chmod world-writable. Never run the smoke script against a real deployment (it tears down CI volumes).
- Remaining: real-model adversarial tests, parser isolation, credential issuer verification, dependency lockfile/image digests, Redis authentication/rate limiting, backup/restore and branch protection.

Legacy SHA-1 identifiers for parent chunks/cards/graph are explicitly non-security hashes to preserve existing collection IDs. Cache keys now use SHA-256. The scanner summary prints only rule identifiers and locations, not matched values. CI-only smoke refuses to run outside GitHub-hosted runners.
