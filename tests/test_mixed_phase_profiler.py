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
