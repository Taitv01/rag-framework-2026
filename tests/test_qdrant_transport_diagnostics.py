"""Transport probe is isolated and never silently retries failed requests."""
from concurrent.futures import Future
from unittest.mock import patch

import pytest

from scripts.benchmark_mixed_read_write import settle_cycle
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


def _future(value=None, error=None):
    result = Future()
    if error is None:
        result.set_result(value)
    else:
        result.set_exception(error)
    return result


def test_settle_cycle_preserves_success_order():
    errors = []
    assert settle_cycle([_future(1.0), _future(2.0)], _future([3.0]), errors) == ([1.0, 2.0], [3.0])
    assert errors == []


def test_settle_cycle_records_both_roles_and_raises_primary():
    primary = TimeoutError("read")
    errors = []
    with pytest.raises(TimeoutError) as caught:
        settle_cycle([_future(error=primary), _future(1.0)],
                     _future(error=RuntimeError("write")), errors)
    assert caught.value is primary
    assert [(e["role"], e["exception"]) for e in errors] == [
        ("reader", "TimeoutError"), ("writer", "RuntimeError")]


def test_settle_cycle_bounds_diagnostics_but_retains_writer():
    errors = []
    with pytest.raises(TimeoutError):
        settle_cycle([_future(error=TimeoutError()) for _ in range(40)],
                     _future(error=ValueError()), errors)
    assert len(errors) == 32
    assert errors[-1]["role"] == "writer"


def test_settle_cycle_writer_failure_never_passes():
    errors = []
    with pytest.raises(ValueError):
        settle_cycle([_future(1.0)], _future(error=ValueError()), errors)
    assert errors[0]["role"] == "writer"
