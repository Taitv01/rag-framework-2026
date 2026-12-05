#!/usr/bin/env bash
# Ephemeral CI keys, not committed or printed. No live provider credentials.
set -euo pipefail
# Destructive teardown is safe only on an ephemeral GitHub-hosted CI runner.
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]] || { echo 'CI-only smoke test'; exit 2; }
export API_KEYS="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export API_READ_KEYS="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export QDRANT_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
  for key in "$API_KEYS" "$API_READ_KEYS" "$QDRANT_API_KEY"; do
    echo "::add-mask::$key"
  done
fi
unset OPENAI_API_KEY ANTHROPIC_API_KEY OPENROUTER_API_KEY
export DEFAULT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
export ENABLE_DOCUMENT_CARDS=false ENABLE_RERANKING=false ENABLE_GRAPH=false ENABLE_CACHE=false
mkdir -p data logs
sudo chown 10001:10001 data logs
phase="compose config"
cleanup() {
  local status=$?
  if [[ "$status" != 0 ]]; then
    printf 'Smoke test failed at phase: %s (exit %s)\n' "$phase" "$status"
    docker compose ps --all || true
  fi
  docker compose down -v --remove-orphans || true
  exit "$status"
}
trap cleanup EXIT
docker compose config --quiet
phase="compose startup"
docker compose up -d --no-build --wait --wait-timeout 600
phase="non-root UID"
uid="$(docker compose exec -T rag-api id -u | tr -d '\r\n')"
[[ "$uid" == 10001 ]] || { echo "Unexpected UID: $uid"; exit 1; }
echo "Non-root UID passed"
phase="runtime file permissions"
docker compose exec -T rag-api python -c '
import os
assert not os.access("/app/src", os.W_OK), "Application source is writable"
assert not os.access("/opt/venv", os.W_OK), "Python venv is writable"
assert os.access("/app/data", os.W_OK), "Data directory is not writable"
assert os.access("/app/logs", os.W_OK), "Log directory is not writable"
'
echo "Runtime file permissions passed"
phase="read-only root filesystem"
cid="$(docker compose ps -q rag-api)"
[[ "$(docker inspect --format '{{.HostConfig.ReadonlyRootfs}}' "$cid")" == true ]]
docker compose exec -T rag-api python -c '
import tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "probe"
    path.write_text("ok")
    assert path.read_text() == "ok"
assert not Path("/app/src").stat().st_mode & 0o002
'
echo "Read-only root filesystem passed"
phase="no runtime package installer"
for interpreter in /usr/local/bin/python /opt/venv/bin/python; do
  docker compose exec -T rag-api "$interpreter" -c '
from importlib.util import find_spec
assert find_spec("pip") is None, "Build-time installer remains importable"
'
done
echo "No runtime package installer passed"
phase="port isolation"
# Inspect actual published port bindings, not the formatting/exit code of compose port.
for service in qdrant redis; do
  cid="$(docker compose ps -q "$service")"
  [[ -n "$cid" ]]
  bindings="$(docker inspect --format '{{len .HostConfig.PortBindings}}' "$cid")"
  [[ "$bindings" == 0 ]] || { echo "$service has published ports"; exit 1; }
done
cid="$(docker compose ps -q rag-api)"
docker inspect --format '{{json .HostConfig.PortBindings}}' "$cid" | python -c '
import json, sys
ports = json.load(sys.stdin)
assert set(ports) == {"8000/tcp"}, "Unexpected API ports"
assert ports["8000/tcp"] == [{"HostIp": "127.0.0.1", "HostPort": "8000"}], "API not loopback-only"
'
echo "Port isolation passed"
phase="API authentication and ingestion"
python - <<'PY'
import os
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

base = "http://127.0.0.1:8000"
admin = os.environ["API_KEYS"]
reader = os.environ["API_READ_KEYS"]

def check(path, expected, method="GET", key=None, data=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    request = Request(base + path, headers=headers, method=method,
                      data=json.dumps(data).encode() if data is not None else None)
    try:
        with urlopen(request, timeout=120) as response:
            status, body = response.status, response.read()
    except HTTPError as error:
        status, body = error.code, error.read()
    print(f"{method} {path}: HTTP {status}, expected {expected}", flush=True)
    assert status == expected, (path, status, expected)
    return json.loads(body)

check("/ready", 200)
check("/documents", 401)
check("/documents", 403, "POST", reader, {"texts": ["forbidden"]})
check("/documents", 200, "POST", admin,
      {"texts": ["Security smoke test: the turtle lives in a lake."],
       "metadatas": [{"source": "smoke.md"}]})
result = check("/search?query=turtle%20lake", 200, "POST", reader)
assert result["count"] > 0
check("/documents", 403, "DELETE", reader, {"filter": {"source": "smoke.md"}})
check("/query/multimodal/url", 403, "POST", reader,
      {"question": "describe", "media": [{"type": "image", "url": "https://example.com/a.png"}]})
print("Docker production authentication, ingestion, retrieval and URL policy passed")
PY
# Query Qdrant without an API key from inside the app network.
phase="Qdrant authentication"
docker compose exec -T rag-api python - <<'PY'
from urllib.request import urlopen
from urllib.error import HTTPError
try:
    urlopen("http://qdrant:6333/collections", timeout=10)
except HTTPError as error:
    assert error.code in (401, 403)
else:
    raise AssertionError("Qdrant accepted unauthenticated access")
print("Qdrant authentication passed")
PY

# Restart the API (not the Qdrant volume) and verify indexed data survives.
# This is a service restart check, not a full disaster recovery drill.
phase="API restart persistence"
docker compose restart rag-api
docker compose up -d --no-build --wait --wait-timeout 600
python - <<'PY'
import os
import json
from urllib.request import Request, urlopen

request = Request("http://127.0.0.1:8000/search?query=turtle%20lake",
                  headers={"X-API-Key": os.environ["API_READ_KEYS"]},
                  method="POST")
with urlopen(request, timeout=120) as response:
    assert response.status == 200
    result = json.load(response)
assert any("turtle lives in a lake" in row["content"] for row in result["results"])
print("API restart persistence passed")
PY
