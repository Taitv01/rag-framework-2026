"""Regression tests for explicit acceptance diagnostics without weakening gates."""
from src.core.nli_evidence_pilot import LABELS, evaluate


def _cases():
    return [{"id": f"{d}-{label}", "domain": str(d), "label": label}
            for d in range(12) for label in LABELS]


def test_nli_failure_diagnostics_expose_missed_labels_and_false_acceptance():
    cases = _cases()
    predictions = [[3 if i == j else 0 for i in range(3)]
                   for _ in range(12) for j in range(3)]
    predictions[0] = [0, 3, 0]  # miss a true entailment
    predictions[3] = [0, 3, 0]  # second missed entailment
    predictions[6] = [0, 3, 0]  # third missed entailment
    predictions[1] = [3, 0, 0]  # incorrectly accept a neutral case
    result = evaluate(cases, predictions)
    assert not result["passed"]
    assert result["gate_failures"]["per_label_minimum"]["entailment"]["actual"] == 9
    assert result["gate_failures"]["accepted_entailment_minimum"]["actual"] == 9
    assert result["gate_failures"]["false_entailment_zero"]["actual"] == 1
    assert result["gate_failures"]["false_entailment_zero"]["required"] == 0
    assert result["false_acceptance_case_ids"] == ["0-neutral"]


def test_nli_success_has_no_gate_failures():
    cases = _cases()
    predictions = [[3 if i == j else 0 for i in range(3)]
                   for _ in range(12) for j in range(3)]
    result = evaluate(cases, predictions)
    assert result["passed"] and result["gate_failures"] == {}
    assert result["false_acceptance_case_ids"] == []
