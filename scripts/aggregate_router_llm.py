"""Aggregate all four independently executed real-LLM benchmark shards."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts.benchmark_router_llm import fixture_digest, load_cases
from src.core.semantic_evidence_adapter import MODEL, REVISION
from src.core.answerability_evidence_adapter import (
    DECODER, QA_REVISION, QA_WEIGHT_SHA256, RERANKER_WEIGHT_SHA256,
)
from src.core.pinned_model_manifests import all_pinned_manifests
from src.evaluation.benchmark import percentile


def typed_calibration_agrees(calibrations):
    """Exact categorical metrics; bounded absolute FP32 threshold variation."""
    keys = {"threshold", "qualified", "domains", "cv_positive_correct",
            "cv_null_correct", "cv_wrong_answers"}
    if len(calibrations) != 4:
        return False
    for row in calibrations:
        if not isinstance(row, dict) or set(row) != keys:
            return False
        if type(row["threshold"]) not in (float, int) or not math.isfinite(row["threshold"]):
            return False
        if not 0.5 <= row["threshold"] <= 1.02 or type(row["qualified"]) is not bool:
            return False
        if any(type(row[k]) is not int for k in keys - {"threshold", "qualified"}):
            return False
        n = row["domains"]
        if not 6 <= n <= 12 or not all(0 <= row[k] <= n for k in ("cv_positive_correct", "cv_null_correct")):
            return False
        if not 0 <= row["cv_wrong_answers"] <= 2 * n:
            return False
        qualified = (row["cv_wrong_answers"] == 0 and row["cv_positive_correct"] * 2 >= n
                     and row["cv_null_correct"] == n)
        if qualified != row["qualified"]:
            return False
    categorical = [{k: row[k] for k in keys - {"threshold"}} for row in calibrations]
    thresholds = [row["threshold"] for row in calibrations]
    return all(row == categorical[0] for row in categorical) and max(thresholds) - min(thresholds) <= 1e-5


def aggregate(reports, dataset="regression"):
    cases, _ = load_cases(dataset)
    expected = [case["id"] for case in cases]
    expected_routes = {case["id"]: case["tags"][0] for case in cases}
    positive_count, negative_count, minimum, per_minimum = (
        (32, 4, 26, 6) if dataset == "regression" else (16, 8, 13, 3))
    errors, rows = [], []
    expected_digest = fixture_digest(dataset)
    dev_digest = hashlib.sha256(Path("evals/evidence_calibration/joint-dev-v1.jsonl").read_bytes()).hexdigest()
    typed_digest = hashlib.sha256(Path("evals/evidence_calibration/typed-groups-v1.jsonl").read_bytes()).hexdigest()
    typed_calibrations = []
    manifests = []
    if len(reports) != 4 or {r.get("shard") for r in reports} != set(range(4)):
        errors.append("missing_or_duplicate_shard")
    for report in reports:
        shard = report.get("shard")
        if (type(shard) is not int or not 0 <= shard < 4
                or report.get("shards") != 4 or not report.get("complete") or not report.get("passed")
                or report.get("dataset") != dataset
                or report.get("fixture_digest") != expected_digest
                or report.get("joint_dev_digest") != dev_digest
                or report.get("typed_dev_digest") != typed_digest
                or report.get("model") != MODEL or report.get("decoder") != DECODER
                or report.get("model_revision") != REVISION
                or report.get("reader_revision") != QA_REVISION
                or report.get("reranker_weight_sha256") != RERANKER_WEIGHT_SHA256
                or report.get("reader_weight_sha256") != QA_WEIGHT_SHA256):
            errors.append("invalid_or_incomplete_shard")
            continue
        typed_calibrations.append(report.get("calibration", {}).get("typed"))
        manifest = report.get("asset_manifests")
        if manifest != all_pinned_manifests():
            errors.append("unapproved_asset_manifest")
        else:
            manifests.append(manifest)
        shard_rows = report["rows"]
        if [r["id"] for r in shard_rows] != expected[shard::4]:
            errors.append("shard_case_mismatch")
        if any(expected_routes.get(row["id"]) != row.get("route") for row in shard_rows):
            errors.append("case_route_mismatch")
        rows.extend(shard_rows)
    if not typed_calibration_agrees(typed_calibrations):
        errors.append("typed_calibration_mismatch")
    if len(manifests) != 4 or any(m != manifests[0] for m in manifests[1:]):
        errors.append("asset_manifest_mismatch")
    if sorted(row["id"] for row in rows) != sorted(expected):
        errors.append("case_coverage_mismatch")
    positives = [row for row in rows if row["route"] != "negative"]
    negatives = [row for row in rows if row["route"] == "negative"]
    correct = sum(row["correct"] for row in positives)
    abstention = sum(row["correct"] for row in negatives)
    per_route = {route: sum(row["correct"] for row in positives if row["route"] == route)
                 for route in ("short", "lexical", "balanced", "broad")}
    wrong_answers = sum(row["status"] == "success" and not row["correct"] for row in rows)
    shadow_rows = [row for row in rows if row.get("shadows")]
    shadow_summary = {}
    for name in ("semantic", "qa", "joint", "typed"):
        decisions = [row["shadows"][name] for row in shadow_rows if name in row["shadows"]]
        shadow_summary[name] = {"cases": len(decisions), "correct": sum(d["correct"] for d in decisions),
                                "wrong_answers": sum(d["answered"] and not d["correct"] for d in decisions)}
    failure_stages = {}
    for row in positives:
        if row["correct"]:
            continue
        stage = row.get("candidates", {}).get("stage", "missing_diagnostics")
        if stage == "candidate_available":
            shadows = row.get("shadows", {})
            stage = ("consensus_disagreement" if any(shadows.get(name, {}).get("correct") for name in ("semantic", "qa"))
                     else "selection_or_answerability_gap")
        failure_stages[stage] = failure_stages.get(stage, 0) + 1
    if any(not row.get("candidates", {}).get("scope_ok") for row in rows):
        errors.append("missing_or_unsafe_candidate_diagnostics")
    joint_rows = [row for row in rows if isinstance(row.get("joint_outcome"), dict)
                  and row["joint_outcome"].get("scope_ok") is True
                  and type(row["joint_outcome"].get("correct")) is bool
                  and type(row["joint_outcome"].get("answered")) is bool]
    if len(joint_rows) != len(rows):
        errors.append("missing_or_unsafe_joint_diagnostics")
    joint_positive = [row for row in joint_rows if row["route"] != "negative"]
    joint_negative = [row for row in joint_rows if row["route"] == "negative"]
    joint_correct = sum(row["joint_outcome"]["correct"] for row in joint_positive)
    joint_abstention = sum(row["joint_outcome"]["correct"] and not row["joint_outcome"]["answered"]
                           for row in joint_negative)
    joint_wrong = sum(row["joint_outcome"]["answered"] and not row["joint_outcome"]["correct"]
                      for row in joint_rows)
    joint_routes = {route: sum(row["joint_outcome"]["correct"] for row in joint_positive
                              if row["route"] == route) for route in per_route}
    joint_result = {"answerable_correct": joint_correct, "abstention_correct": joint_abstention,
                    "wrong_successful_answers": joint_wrong, "per_route_correct": joint_routes,
                    "recovered": sum(row["joint_outcome"]["correct"] and not row["correct"] for row in joint_positive),
                    "regressed": sum(row["correct"] and not row["joint_outcome"]["correct"] for row in joint_rows),
                    "would_meet_quality_floors": (not errors and len(joint_positive) == positive_count
                        and len(joint_negative) == negative_count and joint_wrong == 0
                        and joint_correct >= minimum and joint_abstention == negative_count
                        and all(n >= per_minimum for n in joint_routes.values())
                        and all(row["status"] in ("success", "insufficient_evidence")
                                and row["attempts"] == 1 and row["scope_ok"] for row in joint_rows))}
    typed_rows = [row for row in rows if isinstance(row.get("typed_outcome"), dict)
                  and row["typed_outcome"].get("scope_ok") is True
                  and type(row["typed_outcome"].get("correct")) is bool
                  and type(row["typed_outcome"].get("answered")) is bool]
    if len(typed_rows) != len(rows):
        errors.append("missing_or_unsafe_typed_diagnostics")
    typed_positive = [row for row in typed_rows if row["route"] != "negative"]
    typed_negative = [row for row in typed_rows if row["route"] == "negative"]
    typed_correct = sum(row["typed_outcome"]["correct"] for row in typed_positive)
    typed_abstention = sum(row["typed_outcome"]["correct"] and not row["typed_outcome"]["answered"]
                           for row in typed_negative)
    typed_wrong = sum(row["typed_outcome"]["answered"] and not row["typed_outcome"]["correct"]
                      for row in typed_rows)
    typed_routes = {route: sum(row["typed_outcome"]["correct"] for row in typed_positive
                              if row["route"] == route) for route in per_route}
    typed_calibration = typed_calibrations[0] if typed_calibrations and isinstance(typed_calibrations[0], dict) else {}
    typed_result = {"answerable_correct": typed_correct, "abstention_correct": typed_abstention,
                    "wrong_successful_answers": typed_wrong, "per_route_correct": typed_routes,
                    "recovered": sum(row["typed_outcome"]["correct"] and not row["correct"] for row in typed_positive),
                    "regressed": sum(row["correct"] and not row["typed_outcome"]["correct"] for row in typed_rows),
                    "development": typed_calibration,
                    "shard_calibrations": typed_calibrations,
                    "would_meet_quality_floors": (not errors and typed_calibration.get("qualified") is True
                        and len(typed_positive) == positive_count and len(typed_negative) == negative_count
                        and typed_wrong == 0 and typed_correct >= minimum and typed_abstention == negative_count
                        and all(n >= per_minimum for n in typed_routes.values())
                        and all(row["status"] in ("success", "insufficient_evidence")
                                and row["attempts"] == 1 and row["scope_ok"] for row in typed_rows))}
    passed = (not errors and wrong_answers == 0 and len(positives) == positive_count and len(negatives) == negative_count
              and correct >= minimum and all(n >= per_minimum for n in per_route.values())
              and abstention == negative_count
              and all(row["status"] in ("success", "insufficient_evidence")
                      and row["attempts"] == 1 and row["scope_ok"] for row in rows))
    return {"scope": "authored_vi_extractive_real_llm", "model": MODEL,
            "decoder": DECODER, "dataset": dataset, "passed": passed,
            "fixture_digest": expected_digest, "failure_stages": failure_stages,
            "joint_dev_digest": dev_digest, "joint_counterfactual": joint_result,
            "typed_dev_digest": typed_digest, "typed_counterfactual": typed_result,
            "errors": errors, "asset_manifests": manifests[0] if manifests else {},
            "shadow_comparison": shadow_summary, "rows": rows, "wrong_successful_answers": wrong_answers, "answerable_correct": correct,
            "abstention_correct": abstention, "per_route_correct": per_route,
            "latency_p95_ms": percentile([row["elapsed_ms"] for row in rows], 95) if rows else None,
            "peak_rss_bytes": max((r.get("peak_rss_bytes", 0) for r in reports), default=0)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("regression", "holdout", "attribute"), default="regression")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.input.rglob("router-llm-shard-*.json"))]
    result = aggregate(reports, args.dataset)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
