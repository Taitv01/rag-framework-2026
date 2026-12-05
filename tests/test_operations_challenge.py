from copy import deepcopy
from pathlib import Path

import pytest

from scripts.compare_operations_challenge import evaluate, validate_fixture
from src.evaluation.benchmark import run_retrieval_benchmark

ROOT = Path(__file__).resolve().parents[1] / "evals" / "operations_vi"


def fixture_report():
    cases = validate_fixture(ROOT)
    lookup = {c.question: c for c in cases}

    def retrieve(question, k):
        return [{"source": src, "content": (ROOT / "corpus" / (src + ".md")).read_text(
            encoding="utf-8")} for src in lookup[question].sources][:k]

    return cases, {"configs": {"hybrid": run_retrieval_benchmark(retrieve, cases, k=5)}}


def test_fixture_and_absolute_floors():
    cases, a = fixture_report()
    assert evaluate(a, a, cases)["passed"]
    b = deepcopy(a)
    b["configs"]["hybrid"]["by_tag"]["short"]["recall_at_k"] = .5
    # Even equal relative performance below the absolute floor is rejected.
    result = evaluate(b, b, cases)
    assert not result["passed"]
    assert any(x.get("scope") == "short" and x.get("floor") == .8
               for x in result["failures"])


def test_fixture_binding():
    cases, a = fixture_report()
    a["configs"]["hybrid"]["cases"][0]["id"] = "different"
    with pytest.raises(ValueError, match="fixture"):
        evaluate(a, a, cases)
