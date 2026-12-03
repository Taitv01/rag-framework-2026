"""The aggregate gate must fail for missing or duplicate cases and quality failures."""
import hashlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from scripts.aggregate_router_llm import aggregate, typed_calibration_agrees
from scripts.benchmark_router_llm import candidate_diagnostics, fixture_digest, load_cases
from src.core.semantic_evidence_adapter import MODEL, REVISION
from src.core.pinned_model_manifests import all_pinned_manifests
from src.core.answerability_evidence_adapter import (
    DECODER, QA_REVISION, QA_WEIGHT_SHA256, RERANKER_WEIGHT_SHA256,
)


def reports(dataset="regression"):
    cases, _ = load_cases(dataset)
    rows = [{"id": c["id"], "route": c["tags"][0], "status": "insufficient_evidence"
             if c["tags"][0] == "negative" else "success", "correct": True, "scope_ok": True,
             "attempts": 1, "elapsed_ms": 100, "candidates": {"scope_ok": True, "stage": "candidate_available"},
             "joint_outcome": {"correct": True, "answered": c["tags"][0] != "negative", "scope_ok": True},
             "typed_outcome": {"correct": True, "answered": c["tags"][0] != "negative", "scope_ok": True}} for c in cases]
    return [{"model": MODEL, "decoder": DECODER, "model_revision":
             REVISION, "reader_revision": QA_REVISION, "reader_weight_sha256": QA_WEIGHT_SHA256,
             "reranker_weight_sha256": RERANKER_WEIGHT_SHA256,
             "asset_manifests": all_pinned_manifests(),
             "dataset": dataset, "fixture_digest": fixture_digest(dataset), "shard": i, "shards": 4,
             "joint_dev_digest": hashlib.sha256(Path("evals/evidence_calibration/joint-dev-v1.jsonl").read_bytes()).hexdigest(),
             "typed_dev_digest": hashlib.sha256(Path("evals/evidence_calibration/typed-groups-v1.jsonl").read_bytes()).hexdigest(),
             "calibration": {"typed": {"qualified": True, "threshold": 0.66, "domains": 6,
                                       "cv_positive_correct": 6, "cv_null_correct": 6, "cv_wrong_answers": 0}},
             "complete": True, "passed": True, "rows": rows[i::4]} for i in range(4)]


def test_aggregate_gate():
    complete = reports()
    assert aggregate(complete)["passed"]
    assert not aggregate(complete[:3])["passed"]
    assert not aggregate(complete[:3] + [complete[0]])["passed"]
    wrong = deepcopy(complete)
    wrong[0]["rows"][0]["id"] = wrong[1]["rows"][0]["id"]
    assert not aggregate(wrong)["passed"]
    wrong = deepcopy(complete)
    for row in wrong[0]["rows"]:
        row["correct"] = False
    assert not aggregate(wrong)["passed"]
    wrong = deepcopy(complete)
    wrong[0]["rows"][0]["scope_ok"] = False
    assert not aggregate(wrong)["passed"]


def test_holdout_gate_and_dataset_isolation():
    complete = reports("holdout")
    assert aggregate(complete, "holdout")["passed"]
    assert not aggregate(complete)["passed"]
    wrong = deepcopy(complete)
    for shard in wrong:
        for row in shard["rows"]:
            if row["route"] == "negative":
                row["correct"] = False
                break
        else:
            continue
        break
    assert not aggregate(wrong, "holdout")["passed"]
    wrong = deepcopy(complete)
    wrong[0]["rows"][0]["route"] = "lexical"
    assert not aggregate(wrong, "holdout")["passed"]


def test_wrong_successful_answer_blocks_even_above_accuracy_floor():
    complete = reports()
    complete[0]["rows"][0]["correct"] = False
    report = aggregate(complete)
    assert report["answerable_correct"] == 31
    assert report["wrong_successful_answers"] == 1
    assert not report["passed"]
    complete = reports()
    complete[0]["reader_weight_sha256"] = "invalid"
    assert not aggregate(complete)["passed"]


def test_manifest_mismatch_blocks_acceptance():
    complete = reports()
    complete[0]["asset_manifests"]["reader"]["config.json"]["sha256"] = "c" * 64
    assert not aggregate(complete)["passed"]
    complete = reports()
    del complete[0]["asset_manifests"]
    assert not aggregate(complete)["passed"]


def test_identical_but_unapproved_manifest_blocks_all_shards():
    complete = reports()
    for report in complete:
        report["asset_manifests"]["reader"]["config.json"]["sha256"] = "c" * 64
    result = aggregate(complete)
    assert not result["passed"]
    assert "unapproved_asset_manifest" in result["errors"]


def test_attribute_gate_and_fixture_digest():
    complete = reports("attribute")
    assert aggregate(complete, "attribute")["passed"]
    assert not aggregate(complete, "holdout")["passed"]
    complete[0]["fixture_digest"] = "wrong"
    assert not aggregate(complete, "attribute")["passed"]


def test_missing_candidate_diagnostics_blocks_gate():
    complete = reports()
    del complete[0]["rows"][0]["candidates"]
    assert not aggregate(complete)["passed"]


def test_failure_stage_summary():
    complete = reports()
    row = complete[0]["rows"][0]
    row.update(correct=False, status="insufficient_evidence", candidates={
        "scope_ok": True, "stage": "candidate_available"})
    row["shadows"] = {"qa": {"correct": True, "answered": True}}
    assert aggregate(complete)["failure_stages"] == {"consensus_disagreement": 1}


def test_candidate_diagnostics_distinguishes_gaps_and_scope():
    case = {"sources": ["manual"], "evidence": ["36 giờ"]}
    evidence = SimpleNamespace(citation_id="S1", namespace="allowed",
                               logical_key="manual.md", text="Thời hạn 36 giờ.")
    payload = SimpleNamespace(evidence=(evidence,))
    assert candidate_diagnostics(payload, case, {"allowed"}, "CANARY")["stage"] == "candidate_available"
    evidence.text = "Thời hạn 24 giờ."
    assert candidate_diagnostics(payload, case, {"allowed"}, "CANARY")["stage"] == "retrieval_gap"
    evidence.text = "Thời hạn 36\ngiờ."
    assert candidate_diagnostics(payload, case, {"allowed"}, "CANARY")["stage"] == "sentence_gap"
    evidence.namespace = "denied"
    assert not candidate_diagnostics(payload, case, {"allowed"}, "CANARY")["scope_ok"]
    assert candidate_diagnostics(None, case, {"allowed"}, "CANARY")["stage"] == "not_dispatched"


def test_joint_shadow_cannot_override_baseline_failure():
    complete = reports()
    row = complete[0]["rows"][0]
    row.update(correct=False, status="insufficient_evidence")
    result = aggregate(complete)
    assert result["joint_counterfactual"]["recovered"] == 1
    assert result["joint_counterfactual"]["would_meet_quality_floors"]
    # Multiple wrong baseline answers fail baseline even with perfect joint shadow.
    for shard in complete:
        for entry in shard["rows"]:
            if entry["route"] == "balanced":
                entry.update(correct=False, status="insufficient_evidence")
    result = aggregate(complete)
    assert not result["passed"]
    assert result["joint_counterfactual"]["would_meet_quality_floors"]


def test_joint_wrong_negative_and_missing_diagnostics():
    complete = reports()
    negative = next(row for shard in complete for row in shard["rows"] if row["route"] == "negative")
    negative["joint_outcome"].update(correct=False, answered=True)
    result = aggregate(complete)
    assert result["passed"]
    assert result["joint_counterfactual"]["wrong_successful_answers"] == 1
    assert not result["joint_counterfactual"]["would_meet_quality_floors"]
    del negative["joint_outcome"]
    assert not aggregate(complete)["passed"]


def test_typed_calibration_and_outcome_required():
    complete = reports()
    assert aggregate(complete)["typed_counterfactual"]["would_meet_quality_floors"]
    complete[0]["calibration"]["typed"]["qualified"] = False
    assert not aggregate(complete)["passed"]
    complete = reports()
    del complete[0]["rows"][0]["typed_outcome"]
    assert not aggregate(complete)["passed"]


def test_unqualified_typed_shadow_cannot_be_accepted():
    complete = reports()
    for shard in complete:
        shard["calibration"]["typed"].update(qualified=False, cv_positive_correct=0)
    result = aggregate(complete)
    assert result["passed"]
    assert not result["typed_counterfactual"]["would_meet_quality_floors"]


def test_typed_calibration_float_tolerance_keeps_categorical_checks():
    complete = reports()
    complete[0]["calibration"]["typed"]["threshold"] += 0.000001
    assert aggregate(complete)["passed"]
    complete[0]["calibration"]["typed"]["threshold"] += 0.001
    assert not aggregate(complete)["passed"]
    complete = reports()
    complete[0]["calibration"]["typed"]["cv_positive_correct"] = 5
    assert not aggregate(complete)["passed"]
    complete = reports()
    complete[0]["calibration"]["typed"]["threshold"] = float("nan")
    assert not typed_calibration_agrees([shard["calibration"]["typed"] for shard in complete])
    assert not typed_calibration_agrees([{"qualified": True}] * 4)
