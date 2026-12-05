# Qdrant compatibility baseline

## Evidence and rationale

Run 46891116562, job 143495176551, completed successfully at 100,000 documents and 80 readers per cycle, but emitted a compatibility warning: qdrant-client 1.15.1 versus server 1.20.3. The server image was pulled with digest sha256:688a2aad51c5d5321b475f797ba54d706c712988b80a20d4a56bc70b321f3649.

Freeze the observed image in CI and Compose. Select qdrant-client 1.20.0 (published at https://pypi.org/project/qdrant-client/1.20.0/; release notes https://github.com/qdrant/qdrant-client/releases) in both pyproject.toml and requirements.txt. This candidate has not yet been exercised with the repository. The choice is based on the same minor release as the server, not on verified absence of CVEs or API regressions.

## Acceptance

- Require exact client and server versions on the isolated transaction A/B job before running the unchanged load.
- Run the full CI matrix, knowledge catalog, recovery, real retrieval and mixed read/write workflows.
- Retain all existing integrity, latency and quality thresholds; do not disable client compatibility checks, increase timeouts or reduce workload to pass.
- Inspect 10k/50k/100k results and sustained 100k/80-reader profile; repeated clean runs are needed for stability.
- Check resolver constraints, pip-audit and container scans. Pinning does not fix the existing 13 container CVEs.
- Do not deploy, migrate storage or downgrade a running Qdrant instance based on this change. Existing persistent data requires verified backup, a version-aware upgrade/rollback plan and acceptance in an isolated environment.

## Status

Configuration-only candidate, not yet tested. No production release or merge. The separate dual evidence quality gates, Git history scanner and container scans remain release blockers.

## Acceptance evidence — 772d5dc, 2026-12-02

Transaction A/B run 46906881541 all 3 jobs passed. Job 143551598212 explicitly verified server 1.20.3/client 1.20.0; 100k/80 guarded-to-optimized wall 103.048060412 -> 80.399848321 seconds; read p95 4312.25351225 -> 2857.07595685 ms; refresh ratio 0.45950158; failures empty. Sustained profile run 46906881970 all 4 jobs passed: 100k/80 legacy-to-guarded wall 319.447367418 -> 106.355970653 s, read p95 14220.16655325 -> 4358.39162575 ms, failures empty; 100k/20 wall 334.045128096 -> 74.498218643 s, read p95 17605.39344775 -> 5291.07051975 ms, failures empty. Mixed, real model concurrency, retrieval load, recovery, library, quality and CI passed. Accept the pinned pair for this isolated benchmark configuration. This is one verified full cycle, not a production SLA (read p95 remains above one second), not proof that intermittent timeouts are permanently eliminated, and not authorization for persistent storage migration. Keep exact pins and gates.
