"""NLI label order, abstention and independent pilot acceptance tests."""
import pytest

from src.core.nli_evidence_pilot import LABELS, decide, evaluate


def test_entailment_margin_and_label_order():
    assert decide([2, 0, -1])[:2] == ("entailment", True)
    assert decide([1, 0.9, -1])[:2] == ("entailment", False)
    assert decide([0, 2, -1])[:2] == ("neutral", False)
    assert decide([0, -1, 2])[:2] == ("contradiction", False)
    with pytest.raises(ValueError):
        decide([0, float("nan"), 1])
    with pytest.raises(ValueError):
        decide([0, 1])


def test_pilot_gate_requires_coverage_and_zero_false_entailment():
    cases = [{"id": f"{domain}-{label}", "domain": str(domain), "label": label}
             for domain in range(12) for label in LABELS]
    scores = [[3 if i == j else 0 for i in range(3)] for _ in range(12) for j in range(3)]
    assert evaluate(cases, scores)["passed"]
    scores[1] = [3, 0, 0]
    result = evaluate(cases, scores)
    assert result["false_entailment"] == 1
    assert not result["passed"]
    with pytest.raises(ValueError):
        evaluate(cases[:-1], scores[:-1])
