# Security and recovery v1 — first hardening increment

This is a **draft**, not a production acceptance. Compose binds API to loopback, isolates Qdrant/Redis, requires admin and Qdrant keys, enables production policy and durable job records. Generate unique random keys with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Configure API_KEYS (admin), optional API_READ_KEYS (query/list) and API_WRITE_KEYS (query/list/add/ingest). Delete requires admin. Legacy API_KEYS in development retain full access. Keep secrets outside Git. Reverse proxy TLS is required for remote access. Do not expose the database services. FAISS persisted pickle loading is explicit opt-in (RAG_TRUST_FAISS_INDEX=true only for trusted local indexes).

Ingestion limits and queue backpressure protect against excessive requests; state JSON is atomically replaced. Single API process only. Advanced API durable uploads are spooled beside the state file; queued/running jobs are replayed on restart. Recovery blocks data endpoints until successful; missing or failed recovery needs operator intervention. Jobs without spool payloads require re-upload. State path must be writable by the API user. Replacement stages fresh chunk IDs before deleting old IDs, and cleans staged IDs on write errors when possible. This does not give atomic cross-store transactions or power-loss recovery. Keep backups and test restore; graph/card failures and failures during obsolete-ID cleanup require further work. Failed Markdown loading aborts refresh rather than removing old versions; manifest writes are atomic.

Outstanding acceptance blockers: distributed rate limits, full credential rotation and API integration, cross-store journaled index transactions (including graph/card stores and crash recovery), prompt-injection tests, parser isolation, TLS, real Qdrant fault injection and restore drills, secret/CVE scanning. Do not merge until CI and reviewer acceptance.

The follow-up commit bounds actual ASGI body bytes (including chunked requests), migrates standalone AuthManager plaintext storage to SHA-256 fingerprints atomically, and adds negative-path FAISS trust tests. Existing test fixtures explicitly trust temporary indexes they create. Existing plaintext credentials should still be rotated; old copies/backups may contain them.

Replay is whole-job retry, not intra-document checkpointing or exactly-once semantics. Keep only one API instance per state file and vector collection; do not manually clear recovery records without restoring/verifying the corpus. Normal failed jobs still require resubmission. The default Advanced prompt now explicitly treats retrieved text as untrusted; this is defense in depth, not proof of injection resistance.

## Transactional Index Engine
Production enables a SQLite undo journal by default beside the job state file. See [transactional-index.md](transactional-index.md). The journal protects Qdrant point mutations and the Markdown manifest, not external Neo4j or independent processes.

## Security Acceptance Gate
See [security-acceptance.md](security-acceptance.md) for CI gates and explicit production security boundaries.
