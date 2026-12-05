# Mixed write phase diagnosis

Commit 2ab95d1 passed all four sustained profiles. At 100k/400 reads guarded read wait P95 3050 ms, write hold P95 2972 ms, read P95 4591 ms, write+verify P95 5297 ms. Legacy wall 407.03 s vs guarded 117.27 s.

Source inspection: _refresh_retriever constructs a new RetrieverManager inside the exclusive write lock; _drop_matching scans the in-memory corpus, and _index_loaded_documents computes IDs and updates stores inside the transaction. These are hypotheses, not measured attribution.

Instrument inclusive writer phase durations after initial ingestion: retriever refresh, drop matching, index loaded documents, add chunks, vector delete/persist and journal begin/commit. Nested durations overlap; do not sum them or subtract percentiles. Compare calls, total and P95 with lock statistics. No production code or security gate changes. Next optimize the measured dominant phase with an explicit A/B integrity gate before Knowledge Library migration.
