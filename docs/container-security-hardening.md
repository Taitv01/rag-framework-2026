# Container security hardening — candidate base acceptance

## Baseline (commit 772d5dc)

Security acceptance run 46906881751: static analysis Bandit 0, current Gitleaks 0, prompt regression passed, full history Gitleaks 6 redacted findings. Runtime Python dependency audit passed; image and independent root filesystem scans each reported 13 distinct HIGH/CRITICAL vulnerability IDs and 53 package findings. Reported fixed versions were absent for the observed OS findings; no exemptions. The existing production Dockerfile uses python:3.11-slim-trixie and already upgrades the OS packages, runs non-root and uses the hardened Compose profile. Do not remove OS package records or vulnerable files just to manipulate scanner results.

## Candidate

Use Docker Official Image python:3.11-slim-bookworm only in the new isolated candidate workflow, resolving the exact repository digest before build and storing it as an artifact. Same Dockerfile, requirements, security audit thresholds, Trivy version, independent rootfs scan and smoke script (including API auth, read-only root, non-root UID, port isolation, ingestion, retrieval, restart persistence). Preserve the existing default Trixie image and its Security acceptance workflow byte-for-byte. The candidate cannot override a failed baseline gate or automatically switch production. Bookworm is Debian 12 oldstable under LTS until 2028-06-30, with a shorter support horizon than Trixie and possible package coverage limitations. Official sources: https://www.debian.org/News/2026/20260712 and https://hub.docker.com/_/python/tags?name=3.11-slim- . Candidate is a controlled alternate platform experiment, not an assertion that older OS versions are safer. Dependency resolution and scanner database may differ across jobs; compare inventories, digests, scan dates, package versions and test outcomes before any selection.

## Acceptance

Require successful build, runtime packaging checks, both pip-audits, zero HIGH/CRITICAL findings in both Trivy scans, and all existing Docker Compose smoke assertions. Keep fail-closed exit codes and collect reports even if individual scans fail. Assess package support (including LTS coverage), feature parity, upgrades, backup/rollback, and actual image reproducibility before changing the default. No scanner exclusions, no ignore-unfixed, no production deployment. If the candidate does not meet every criterion, do not adopt it. Historical Gitleaks requires separate reviewed remediation and any destructive history operation requires explicit owner authorization.

## Remaining quality gate

Consensus unchanged in this round: regression 25/32 (8/8/2/7), holdout 13/16 (4/4/1/4), 12/12 negatives, zero wrong successful answers, 112 integrated tests (197 cumulative), 11 model assets locked and verified. Both quality gates fail; no free-form LLM acceptance. Model and thresholds frozen. No claim of production readiness.
