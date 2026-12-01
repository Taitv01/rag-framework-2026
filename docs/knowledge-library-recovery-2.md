# Knowledge Library 2.0.5b — authenticated backup and migration

f6b8a85: 26/26 library tests passed including partial-loss repair; all other completed non-security workflows passed at review, Quality Gate was initially still running.

Explicit migration requires the caller-approved, unchanged, all-ready dry-run plan; stages into a private new catalog, verifies source bytes and reruns the audit before publishing, leaves original files intact and refuses overwrite. Only supported extractable formats; legacy category is reclassified, old ID retained, no legacy version history reconstructed. Requires trusted, quiesced legacy directory; not a concurrent untrusted-filesystem migration. Publication failure may leave a new incomplete directory; never use it without checking successful return.

Authenticated backup uses HMAC-SHA256 with caller-owned >=32-byte secret, signed manifest with snapshot digest/length/catalog ID/counts. Restore authenticates before opening SQLite, copies to private temp and verifies bytes, preserves target binding. No encryption, key management, anti-rollback or full coordinated Qdrant snapshot. Stop original owner before restoring. Missing vector collection can be rebuilt from catalog via reconciliation and replay using same journal topology; new CI drill tests service-backed collection loss and RAG close/reopen (not Qdrant server crash). No automatic deletion of orphans. No production changes or merge.

Remaining: retry/backoff/dead-letter policy, OCR, sandboxed parser, scale benchmark and security blockers. Do not claim full production recovery yet.
