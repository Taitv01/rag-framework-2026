"""NLI label order, abstention and independent pilot acceptance tests."""
import pytest

from src.core.nli_evidence_pilot import LABELS, calibration_margin, decide, evaluate


def test_entailment_margin_and_label_order():
    assert decide([2, 0, -1])[:2] == ("entailment", True)
    assert decide([1, 0.9, -1])[:2] == ("entailment", False)
    assert decide([0, 2, -1])[:2] == ("neutral", False)
    assert decide([0, -1, 2])[:2] == ("contradiction", False)
    with pytest.raises(ValueError):
        decide([0, float("nan"), 1])
    with pytest.raises(ValueError):
        decide([0, 1])


def test_calibration_abstains_at_a_false_accept_margin_and_rejects_overlap():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "evals/nli_vi_pilot_v1"
    def load(name):
        return [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines()]
    calibration, evaluation = load("calibration.jsonl"), load("pairs.jsonl")
    scores = [[4, 0, 0] if c["label"] == "contradiction" else [1, 2, 3] for c in calibration]
    margin = calibration_margin(calibration, scores, evaluation)
    assert not decide([4, 0, 0], margin)[1]
    assert decide([5, 0, 0], margin)[1]
    with pytest.raises(ValueError, match="overlaps"):
        calibration_margin(calibration, scores, evaluation + calibration[:1])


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
