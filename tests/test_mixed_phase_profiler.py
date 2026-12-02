"""Tests for benchmark-only phase instrumentation."""
import pytest
from scripts.benchmark_mixed_read_write import PhaseProfiler


def test_phase_profiler_preserves_result_and_exception():
    class Target:
        def operation(self, value):
            if value is None:
                raise ValueError("expected")
            return value + 1

    target = Target()
    profiler = PhaseProfiler()
    profiler.instrument(target, "operation", "test")
    assert target.operation(2) == 3
    with pytest.raises(ValueError, match="expected"):
        target.operation(None)
    row = profiler.report()["test"]
    assert row["calls"] == 2
    assert row["total_ms"] >= 0
    assert row["p95_ms"] >= 0


def test_instrument_writer_keeps_collection_identity():
    from types import SimpleNamespace
    from scripts.benchmark_mixed_read_write import instrument_writer

    def operation():
        return "unchanged"

    rag = SimpleNamespace(
        _refresh_retriever=operation, _drop_matching=operation,
        _index_loaded_documents=operation, _add_chunks_to_vector_store=operation,
        vector_store=SimpleNamespace(delete=operation, persist=operation,
                                     config=SimpleNamespace(collection_name="mixed_test")),
        _journal=SimpleNamespace(begin=operation, commit=operation),
    )
    profiler = instrument_writer(rag)
    assert rag.vector_store.config.collection_name == "mixed_test"
    assert rag._journal.commit() == "unchanged"
    assert profiler.report()["journal_commit"]["calls"] == 1


def test_timed_lock_records_failed_hold():
    from contextlib import nullcontext
    from types import SimpleNamespace
    import pytest
    from scripts.benchmark_mixed_read_write import TimedLock

    lock = TimedLock(SimpleNamespace(read=nullcontext))
    with pytest.raises(RuntimeError):
        with lock.read():
            raise RuntimeError("failed read")
    assert lock.report()["read"]["samples"] == 1
