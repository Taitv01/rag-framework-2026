"""Fail closed if the isolated transaction benchmark uses an unapproved Qdrant pair."""
import json
from importlib.metadata import version

import httpx

from scripts.benchmark_retrieval_load import require_ci


EXPECTED_CLIENT = "1.20.0"
EXPECTED_SERVER = "1.20.3"


def main():
    require_ci()
    # Fixed CI loopback target; never use an arbitrary remote server or credentials.
    with httpx.Client(timeout=5, trust_env=False) as client:
        response = client.get("http://127.0.0.1:6333/")
        response.raise_for_status()
        server = response.json()["version"]
    installed = version("qdrant-client")
    print(json.dumps({"qdrant_server": server, "qdrant_client": installed}), flush=True)
    if server != EXPECTED_SERVER or installed != EXPECTED_CLIENT:
        raise RuntimeError("Unapproved Qdrant server/client versions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
