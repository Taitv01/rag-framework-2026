# Knowledge Library 2.0.5a — completeness and catalog recovery

f580486 passed all 22 library acceptance tests and all other non-security workflows. Security remains blocked.

Add durable per-logical-key index receipts (revision, original digest, count and sorted chunk/text fingerprint). Sink records receipt only after journaled RAG commit, before outbox ACK, and only for the still-current event. Missing receipts for existing active documents trigger one-time reindex during reconciliation. A failed receipt leaves event pending; no cross-store atomicity. Reconciliation detects partial committed loss and content/ID drift against receipts; existing memory/vector divergence fails closed. Fingerprints do not validate embedding values or all metadata, and cannot prove original parser completeness. No external writers allowed.

Online SQLite backup uses backup API, verifies structural integrity, foreign keys, desired-state outbox and blob hashes, publishes without overwrite; restore into a new directory preserves catalog ID, history, pending events, receipts and target binding. Trusted local filesystem supporting hard links, no encryption/authenticated backup manifest, no coordinated Qdrant snapshot. Stop original owner before restore, reconcile before serving. Legacy manifest dry run verifies local paths and SHA-256, flags conflicts, no migration writes yet. Actual migration execution, restored Qdrant restart drill and retry policy remain next. No production deployment or merge.

Acceptance extends library CI with backup/restore, corrupt snapshot rejection, legacy dry-run and actual Qdrant partial chunk loss repair.
