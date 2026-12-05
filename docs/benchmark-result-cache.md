# Benchmark Result Cache & Intelligent Change Detection v1

## Scope and safety
This is an advisory evidence cache, not an acceptance gate. It never turns a cached, skipped, queued, interrupted or failed run into PASS. CI tests, security checks, quality thresholds and required real-model/performance acceptance remain intact. No automatic skipping of heavy gates is enabled.

- `plan` compares exact Git commit trees (path, blob, mode), including deletion and rename; only the two named operational policy documents are excluded. Every other change, including unknown paths, invalidates the input fingerprint. Missing refs fail conservatively to run_or_review. PR synchronization uses the previous head when supplied by GitHub; other events fall back to the PR base or a conservative unknown.
- `context` records a variant, Python/platform metadata, hashed package inventory and explicitly supplied input-file SHA-256 values. Package inventory text and tokens are not stored. Environment metadata is not a complete hardware or remote model identity; do not compare performance across runners or infer equivalence from a hit.
- `record` writes an immutable content-addressed directory after a successful pilot job. Manifest includes source commit, run ID, age and report hashes. `lookup` validates exact identity, age (14 days), report set and SHA-256 digests. It returns exit 3 for miss. Verify source run success and artifact provenance in GitHub before using a hit; checksums are not signatures. Use only trusted artifacts, never cache entries produced by untrusted PRs as authoritative acceptance.

## Integration
Lightweight CI logs a change plan; it does not change test selection. The qdrant-transport-ab pilot records a separate small artifact after a successful run; original report and acceptance artifacts are unchanged. Cache export is best effort and does not alter benchmark conclusions. The R03 cache contains only the report, not the listening pack; owner review still requires original audio and feedback. Qdrant timing is historical evidence only, never current-run performance.

## Local usage
```
python scripts/benchmark_result_cache.py plan --base OLD_SHA --head NEW_SHA
python scripts/benchmark_result_cache.py context --variant VARIANT > context.json
python scripts/benchmark_result_cache.py lookup --cache DOWNLOADED_CACHE_DIRECTORY --commit NEW_SHA --benchmark BENCHMARK_NAME --context context.json
python -m unittest discover -s tests -p 'test_benchmark_result_cache.py' -v
```
For lookup, use the same explicit input-file arguments as recording, and obtain the cache directory from a trusted successful GitHub run. Context changes, missing inputs, changed tracked files, expired artifacts or corruption mean miss or review, not approval. For historical document-only review a copied manifest context can locate old evidence, but does not establish a current environment match. A future stage can implement trusted artifact discovery and selective execution only after real A/B validation.

Initial commit uses [skip ci] to avoid spending minutes. The unit tests were executed in an isolated local Git fixture; GitHub runner integration and cost reduction are not yet measured. No historical branch is rewritten.
