from copy import deepcopy

import pytest

from scripts.compare_adaptive_hybrid import compare
from src.evaluation.benchmark import RETRIEVAL_METRICS


def report():
    metrics = dict.fromkeys(RETRIEVAL_METRICS, 1.0)
    cases = [{"id": str(i), "question": "Thạch Sanh", "tags": ["fact"],
              "expected_sources": ["a"], "error": None, **metrics} for i in range(5)]
    return {"configs": {"hybrid": {"summary": {"k": 5, **metrics},
            "cases": cases, "by_tag": {"fact": {"cases": 5, **metrics}}}}}


def test_report_accepts_equal_and_rejects_regression():
    a = report()
    b = deepcopy(a)
    assert compare(a, b)["passed"]
    b["configs"]["hybrid"]["by_tag"]["fact"]["recall_at_k"] = 0.9
    assert not compare(a, b)["passed"]


def test_report_rejects_changed_cases():
    a = report()
    b = deepcopy(a)
    b["configs"]["hybrid"]["cases"][0]["id"] = "different"
    with pytest.raises(ValueError):
        compare(a, b)
