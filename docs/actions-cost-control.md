# Actions resource control — RAG Framework 2026

- Standard CI runs for pull requests, master pushes and manual dispatch, not duplicate feature-branch pushes. Keep all three Python versions, Qdrant service, lint and complete tests. Each CI job has a 20-minute safety timeout; timeout means failure, not acceptance.
- Expensive acceptance workflows keep their existing path filters, matrices, test commands, thresholds and artifacts. For workflows lacking concurrency protection, cancel obsolete in-progress PR runs for the same ref; manual diagnostics remain distinct from other workflow names. An interrupted run is not acceptance evidence.
- A long-lived PR can match many path filters because GitHub evaluates the cumulative PR diff. Do not disable security or acceptance gates to hide failures. For targeted work, use a narrowly scoped follow-up PR or intentional manual diagnostics where supported, and require full current-commit evidence before release.
- Do not rerun successful jobs unnecessarily; record commit SHA and matching inputs/config. Public standard hosted runners are preferred; never use a persistent personal runner for untrusted public PRs.
- This policy commit uses `[skip ci]` to avoid a new fan-out. A subsequent intentional run is necessary to validate it. No acceptance status is implied.

- v2 request controls supersede the earlier plain-text request guidance; see docs/benchmark-result-cache.md. No cache hit grants fresh acceptance. Optional selective Qdrant diagnostics run only from a separate trusted diagnostics/selective-* branch with an explicit request. The original full PR diagnostic remains unchanged.
