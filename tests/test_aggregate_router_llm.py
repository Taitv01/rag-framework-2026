"""The aggregate gate must fail for missing or duplicate cases and quality failures."""
import json
from copy import deepcopy

from scripts.aggregate_router_llm import aggregate
from scripts.benchmark_router_llm import FIXTURE, NEGATIVE
from src.core.semantic_evidence_adapter import MODEL, REVISION, DECODER


def reports():
    cases = [json.loads(line) for line in (FIXTURE / "golden.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    cases += [{"id": key, "tags": ["negative"]} for key, _ in NEGATIVE]
    rows = [{"id": c["id"], "route": c["tags"][0], "status": "insufficient_evidence"
             if c["tags"][0] == "negative" else "success", "correct": True, "scope_ok": True,
             "attempts": 1, "elapsed_ms": 100} for c in cases]
    return [{"model": MODEL, "decoder": DECODER, "model_revision":
             REVISION, "shard": i, "shards": 4,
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
