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
