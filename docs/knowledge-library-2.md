# Knowledge Library 2.0 — catalog foundation

Transaction optimization e35eef6 passed 10k/50k/100k A/B. At 100k refresh total fell 39.98s to 20.65s, read P95 4843 to 3503ms. Candidate remains opt-in; production latency and security remain unresolved.

Phase 2.0.1: independent SQLite catalog, SHA-256 blob deduplication, stable caller-provided logical keys, immutable logical revisions, atomic version and blob commit, idempotency, soft archive, active category pagination and integrity verification. Metadata is nested and cannot override system fields. Local trusted filesystem only, bounded 32 MiB per document; no physical purge. Existing LibraryManager and JSON manifests untouched. No automatic migration, classification, API wiring or Qdrant synchronization yet. Future integration requires a durable indexing outbox and reconciliation, explicit migration dry run, backup/restore validation and end-to-end tests before adoption.

Usage: from src.core.knowledge_catalog import KnowledgeCatalog; catalog = KnowledgeCatalog(root); catalog.put("finance/report.txt", b"content", category="finance"); catalog.read("finance/report.txt").

Tests include concurrent independent connections, idempotency, same-name different keys, rollback on injected SQL failure, corrupted blob rejection, history and pagination. No claims of CI pass until workflow completes.
