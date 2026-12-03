"""CI-only Qdrant transport A/B, no retries or changed request deadlines."""
from contextlib import contextmanager
from importlib.metadata import version
import os
from unittest.mock import patch

URL = "http://127.0.0.1:6333"
MODES = ("default", "no_keepalive")


def transport_mode():
    mode = os.environ.get("RAG_BENCHMARK_QDRANT_TRANSPORT", "default")
    if mode not in MODES:
        raise ValueError("Invalid benchmark transport")
    return mode


def transport_metadata():
    return {"mode": transport_mode(), "qdrant_client": version("qdrant-client"),
            "httpx": version("httpx"), "httpcore": version("httpcore"),
            "langchain_qdrant": version("langchain-qdrant")}


@contextmanager
def benchmark_transport():
    mode = transport_mode()
    if mode == "default":
        yield
        return
    if (os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("RAG_LOAD_TEST_ISOLATED") != "1"
            or os.environ.get("QDRANT_API_KEY")):
        raise RuntimeError("Transport experiment requires credential-free isolated CI")
    from httpx import Limits
    from qdrant_client import QdrantClient
    from src.core.vector_store import VectorStoreManager

    original = VectorStoreManager._qdrant_client

    def no_keepalive(manager):
        if manager._client_owner is not None:
            return original(manager)
        if manager.config.url != URL or manager.config.api_key:
            raise ValueError("Transport experiment requires the isolated service")
        # Keep HTTPX default connection capacity; alter reuse only.
        return QdrantClient(url=URL, limits=Limits(max_connections=100, max_keepalive_connections=0))

    with patch.object(VectorStoreManager, "_qdrant_client", no_keepalive):
        yield
