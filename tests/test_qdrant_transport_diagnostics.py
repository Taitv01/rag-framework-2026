"""Transport probe is isolated and never silently retries failed requests."""
from unittest.mock import patch

import pytest

from scripts.qdrant_transport_diagnostics import benchmark_transport, transport_mode
from src.core.vector_store import VectorStoreManager


def test_transport_default_and_invalid(monkeypatch):
    monkeypatch.delenv("RAG_BENCHMARK_QDRANT_TRANSPORT", raising=False)
    original = VectorStoreManager._qdrant_client
    with benchmark_transport():
        assert VectorStoreManager._qdrant_client is original
    monkeypatch.setenv("RAG_BENCHMARK_QDRANT_TRANSPORT", "invalid")
    with pytest.raises(ValueError):
        transport_mode()


def test_transport_requires_isolated_ci(monkeypatch):
    monkeypatch.setenv("RAG_BENCHMARK_QDRANT_TRANSPORT", "no_keepalive")
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    with pytest.raises(RuntimeError):
        with benchmark_transport():
            pass


def test_transport_preserves_default_timeout_and_rejects_other_hosts(monkeypatch):
    monkeypatch.setenv("RAG_BENCHMARK_QDRANT_TRANSPORT", "no_keepalive")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RAG_LOAD_TEST_ISOLATED", "1")
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    original = VectorStoreManager._qdrant_client
    with patch("qdrant_client.QdrantClient") as client:
        with benchmark_transport():
            store = VectorStoreManager("qdrant", url="http://127.0.0.1:6333")
            assert store._qdrant_client() is client.return_value
            kwargs = client.call_args.kwargs
            assert kwargs["limits"].max_keepalive_connections == 0
            assert kwargs["limits"].max_connections == 100
            assert "timeout" not in kwargs
            with pytest.raises(ValueError):
                VectorStoreManager("qdrant", url="http://other.invalid:6333")._qdrant_client()
    assert VectorStoreManager._qdrant_client is original
