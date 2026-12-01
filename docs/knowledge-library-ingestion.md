# Knowledge Library 2.0.4 — multi-format ingestion foundation

f7d40a8 acceptance passed 12/12 including live Qdrant synthetic-embedding integration, rollback and replay. All non-security workflows passed.

Opt-in ingest_document validates and extracts original bytes before catalog commit, uses existing Vietnamese keyword classifier, stores tags, short summary, parser version, section count and isolated user metadata. Sink reuses same extractor and passes positional metadata only. Supports UTF-8 TXT/Markdown, HTML, CSV, JSON, DOCX paragraphs, and text-layer PDF. Original bytes retained, no changes to old library manager or public API. Exact SHA-256 deduplication remains; semantic near-duplicates are not implemented.

Temporary parser filenames are fixed, not derived from logical keys. Input cap 32 MiB, DOCX declared expansion cap 128 MiB, post-extraction cap 4M characters/20k sections. These are not parser sandbox or hard CPU/memory limits; parsers accept trusted local documents only. PDF pages without text are skipped by existing loader, fully image-only files rejected; OCR, table/layout fidelity, old binary DOC, mixed scanned PDF detection, parser upgrade migration and chunk completeness ledger are deferred. Raw catalog.put bypasses prevalidation, so unsupported data can still block outbox. No automatic retry or production activation.

Acceptance: deterministic format fixtures, PDF text/blank PDF, classification and idempotency, invalid data leaves catalog/outbox unchanged, real Qdrant CSV update/replay. Synthetic embeddings only. Security acceptance still blocked; no merge.
