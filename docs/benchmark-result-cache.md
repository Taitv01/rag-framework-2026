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

## Version 2.0 — trusted discovery and Selective Benchmark Executor 1.0

The stdlib-only `scripts/selective_benchmark.py` adds read-only bounded GitHub artifact discovery (up to two pages and four candidate run checks per variant). It requires same-repository, owner-triggered successful push/manual runs, first attempt, allowed workflow path, source SHA, matching tracked-tree fingerprint, GitHub ZIP SHA-256 and internal report SHA-256, 14-day freshness and safe archive layout. It rejects pull-request artifacts, forks, expired or unsigned-by-API-digest archives, unknown commits and unexpected files. A hit is historical only, not proof of the current runtime, human approval or fresh performance. API errors or missing metadata are misses. No token is forwarded to artifact storage. The two exact request envelopes are excluded from the input fingerprint (scope/variant remains explicit); existing v1 entries may miss after migration. All other source/config/dependency changes invalidate the conservative fingerprint.

The executor plans atomic groups, not individual arms. Missing/non-ancestor base or unknown changes selects the full diagnostic set in auto mode. RAG mixed_read_write.py alone selects sustained; retrieval_load.py affects both because sustained imports it. R03 remains indivisible. Explicit scope is diagnostic only, never full acceptance; the standard RAG PR workflow, security checks, CI and thresholds are unchanged. Job-minute ceilings are the sum of existing job timeouts (not billing estimates, no account-wide quota check). A budget miss or no-input-change plan fails the request rather than marking it passed. The hosted planner adds at most five job-minutes per request. Historical hits are reported with source run/artifact IDs and are not used to bypass an approved fresh run.

### Explicit request

Create a new branch named diagnostics/selective-<unique> from this updated development branch, **without opening a PR**. Then commit the request file on that isolated branch without [skip ci]. Only the dedicated selective diagnostic workflow should trigger; the existing full PR gate is untouched. Manual dispatch may be unavailable until the workflow exists on the default branch.

File: `.github/benchmark-requests/selective.json`

```json
{
  "request_id": "example-001",
  "scope": "sustained",
  "base_sha": "",
  "budget_job_minutes": 120
}
```

Scopes: retrieval, sustained, full, auto (120 minutes per pair; 240 full). Use a verified ancestor commit SHA for auto; empty base is conservative full selection in auto. The request ID must be unique. Do not modify source and request marker in an unreviewed push. The selection-plan artifact records selected groups, budget and historical evidence. Fresh jobs run original commands with unchanged acceptance criteria; results from this diagnostic workflow are not a full release gate.

Local plan without spending runner time:
```sh
python scripts/selective_benchmark.py --repo TaiAI-Labs/rag-framework-2026 --head "$(git rev-parse HEAD)" --scope sustained --budget 120
python -m unittest discover -s tests -p 'test_selective_benchmark.py' -v
```

Add --discover with GH_TOKEN set to a read-only token for live artifact lookup. Do not commit a token. Discovery reports identifiers, not automatic artifact restoration. Ten isolated fixture tests passed; live API/ZIP compatibility, workflow execution and A/B savings remain unverified. The initial migration commit uses [skip ci] and is not CI acceptance.
