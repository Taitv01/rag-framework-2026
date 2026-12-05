# Mixed read/write sustained profile

Baseline a9d7eef passed 10k/50k/100k synthetic smoke (80 reads, 3 upserts, 1 delete per engine). At 100k guarded read P95 was 3051 ms and write+verify P95 4298 ms; not a production SLA.

The additional profile runs five waves, eight reader workers plus one writer, 20 or 80 reads per wave, 15 upserts and five deletes per engine. A barrier synchronizes first reader and writer submissions; it does not guarantee overlapping lock ownership. Each wave preserves committed version, filter and final count checks. Lock wait/hold P95 is measured by a benchmark-only wrapper; application locks are unchanged. Samples include verification reads. No latency threshold is imposed until repeatable evidence exists. Synthetic embeddings only; not a long-running soak test.

Next: use the lock timing evidence to isolate index rebuild vs vector store costs; preserve rollback and security gates. Knowledge Library 2.0 remains pending. Existing library manager has filename collision, non-atomic JSON manifest and caller metadata override risks; address these separately before migration.
