"""The aggregate gate must fail for missing or duplicate cases and quality failures."""
from copy import deepcopy

from scripts.aggregate_router_llm import aggregate
from scripts.benchmark_router_llm import load_cases
from src.core.semantic_evidence_adapter import MODEL, REVISION
from src.core.pinned_model_manifests import all_pinned_manifests
from src.core.answerability_evidence_adapter import (
    DECODER, QA_REVISION, QA_WEIGHT_SHA256, RERANKER_WEIGHT_SHA256,
)


def reports(dataset="regression"):
    cases, _ = load_cases(dataset)
    rows = [{"id": c["id"], "route": c["tags"][0], "status": "insufficient_evidence"
             if c["tags"][0] == "negative" else "success", "correct": True, "scope_ok": True,
             "attempts": 1, "elapsed_ms": 100} for c in cases]
    return [{"model": MODEL, "decoder": DECODER, "model_revision":
             REVISION, "reader_revision": QA_REVISION, "reader_weight_sha256": QA_WEIGHT_SHA256,
             "reranker_weight_sha256": RERANKER_WEIGHT_SHA256,
             "asset_manifests": all_pinned_manifests(),
             "dataset": dataset, "shard": i, "shards": 4,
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
