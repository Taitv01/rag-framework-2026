#!/usr/bin/env bash
# Scan the merged filesystem independently of image-layer SBOM metadata.
# Only on disposable GitHub-hosted runners; no execution of exported files.
set -euo pipefail
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]] || { echo 'CI-only scan'; exit 2; }
image="$1"
report="$2"
work="$(mktemp -d "${RUNNER_TEMP}/rag-rootfs.XXXXXX")"
cid=""
cleanup() {
  if [[ -n "$cid" ]]; then docker rm -f "$cid" >/dev/null || true; fi
  sudo rm -rf -- "$work"
}
trap cleanup EXIT
cid="$(docker create "$image")"
# Preserve the final dpkg database and Python metadata, not a list of image layers.
docker export "$cid" -o "$work/rootfs.tar"
mkdir "$work/rootfs"
sudo tar --extract --file "$work/rootfs.tar" --directory "$work/rootfs" --no-same-owner --no-same-permissions
rm "$work/rootfs.tar"
status=0
docker run --rm -v "$work/rootfs:/rootfs:ro" -v "$(dirname "$report"):/reports" \
  aquasec/trivy:0.76.1 rootfs --scanners vuln --severity HIGH,CRITICAL \
  --exit-code 1 --format json --output "/reports/$(basename "$report")" \
  --timeout 15m /rootfs || status=$?
python scripts/security_scan_summary.py trivy "$report"
exit "$status"
