"""Isolated multilingual NLI pilot; no live router or generation integration."""
import math

LABELS = ("entailment", "neutral", "contradiction")
MIN_MARGIN = 0.5


def decide(logits, min_margin=MIN_MARGIN):
    if len(logits) != len(LABELS) or any(not math.isfinite(value) for value in logits):
        raise ValueError("Invalid NLI logits")
    ranked = sorted(range(3), key=lambda i: (-logits[i], i))
    label = LABELS[ranked[0]]
    margin = logits[ranked[0]] - logits[ranked[1]]
    return label, label == "entailment" and margin >= min_margin, margin


def calibration_margin(cases, predictions, evaluation_cases):
    """Choose an abstention threshold on a separate labeled split only."""
    if not cases or len(cases) != len(predictions):
        raise ValueError("Incomplete calibration")
    if {c["label"] for c in cases} != set(LABELS):
        raise ValueError("Incomplete calibration labels")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate calibration ID")
    for field in ("id", "domain", "premise", "hypothesis"):
        if {c[field] for c in cases} & {c[field] for c in evaluation_cases}:
            raise ValueError("Calibration overlaps evaluation")
    threshold = MIN_MARGIN
    for case, scores in zip(cases, predictions):
        _, accepted, margin = decide(scores)
        if accepted and case["label"] != "entailment":
            threshold = max(threshold, math.nextafter(margin, math.inf))
    return threshold


def evaluate(cases, predictions, min_margin=MIN_MARGIN):
    if len(cases) != 36 or len(predictions) != len(cases):
        raise ValueError("Incomplete pilot")
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Duplicate case")
    domains = {row["domain"] for row in cases}
    if len(domains) != 12:
        raise ValueError("Unexpected domain coverage")
    for domain in domains:
        if sorted(row["label"] for row in cases if row["domain"] == domain) != sorted(LABELS):
            raise ValueError("Missing contrastive label")
    correct = dict.fromkeys(LABELS, 0)
    confusion = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    accepted_true = accepted_false = 0
    rows = []
    false_acceptance_case_ids = []
    for case, logits in zip(cases, predictions):
        label, accepted, margin = decide(logits, min_margin)
        expected = case["label"]
        correct[expected] += label == expected
        confusion[expected][label] += 1
        accepted_true += accepted and expected == "entailment"
        accepted_false += accepted and expected != "entailment"
        if accepted and expected != "entailment":
            false_acceptance_case_ids.append(case["id"])
        rows.append({"id": case["id"], "expected": expected, "predicted": label,
                     "accepted": accepted, "margin": margin})
    gate_failures = {}
    missed = {label: {"actual": count, "required": 10}
              for label, count in correct.items() if count < 10}
    if missed:
        gate_failures["per_label_minimum"] = missed
    if accepted_true < 10:
        gate_failures["accepted_entailment_minimum"] = {"actual": accepted_true, "required": 10}
    if accepted_false:
        gate_failures["false_entailment_zero"] = {"actual": accepted_false, "required": 0}
    return {"passed": not gate_failures,
            "gate_failures": gate_failures,
            "false_acceptance_case_ids": false_acceptance_case_ids,
            "correct": sum(correct.values()), "total": len(cases),
            "per_label_correct": correct, "confusion": confusion,
            "accepted_entailment": accepted_true, "false_entailment": accepted_false,
            "min_margin": min_margin, "accuracy": sum(correct.values()) / len(cases),
            "acceptance_coverage": (accepted_true + accepted_false) / len(cases),
            "rows": rows}
