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
export OPENAI_API_KEY="" ANTHROPIC_API_KEY="" OPENROUTER_API_KEY=""
export DEFAULT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
export ENABLE_DOCUMENT_CARDS=false ENABLE_RERANKING=false ENABLE_GRAPH=false ENABLE_CACHE=false
mkdir -p data logs
sudo chown 10001:10001 data logs
trap 'docker compose down -v --remove-orphans' EXIT
docker compose config --quiet
docker compose up -d --no-build --wait --wait-timeout 600
test "$(docker compose exec -T rag-api id -u)" = 10001
test -z "$(docker compose port qdrant 6333 2>/dev/null || true)"
test -z "$(docker compose port redis 6379 2>/dev/null || true)"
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
