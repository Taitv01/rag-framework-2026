"""Aggregate all four independently executed real-LLM benchmark shards."""
import argparse
import json
from pathlib import Path

from scripts.benchmark_router_llm import FIXTURE, MODEL, NEGATIVE
from src.evaluation.benchmark import percentile


def aggregate(reports):
    expected = [json.loads(line)["id"] for line in (FIXTURE / "golden.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()] + [key for key, _ in NEGATIVE]
    errors, rows = [], []
    if len(reports) != 4 or {r.get("shard") for r in reports} != set(range(4)):
        errors.append("missing_or_duplicate_shard")
    for report in reports:
        shard = report.get("shard")
        if (type(shard) is not int or not 0 <= shard < 4
                or report.get("shards") != 4 or not report.get("complete") or not report.get("passed")
                or report.get("model") != MODEL or report.get("decoder") != "pointwise_binary_margin_v2"
                or report.get("model_revision") != "fb163acb387a011a0cd205b259aa1b253299a05d"):
            errors.append("invalid_or_incomplete_shard")
            continue
        shard_rows = report["rows"]
        if [r["id"] for r in shard_rows] != expected[shard::4]:
            errors.append("shard_case_mismatch")
        rows.extend(shard_rows)
    if sorted(row["id"] for row in rows) != sorted(expected):
        errors.append("case_coverage_mismatch")
    positives = [row for row in rows if row["route"] != "negative"]
    negatives = [row for row in rows if row["route"] == "negative"]
    correct = sum(row["correct"] for row in positives)
    abstention = sum(row["correct"] for row in negatives)
    per_route = {route: sum(row["correct"] for row in positives if row["route"] == route)
                 for route in ("short", "lexical", "balanced", "broad")}
    passed = (not errors and len(positives) == 32 and len(negatives) == 4
              and correct >= 26 and all(n >= 6 for n in per_route.values()) and abstention == 4
              and all(row["status"] in ("success", "insufficient_evidence")
                      and row["attempts"] == 1 and row["scope_ok"] for row in rows))
    return {"scope": "authored_vi_extractive_real_llm", "model": MODEL,
            "decoder": "pointwise_binary_margin_v2", "passed": passed,
            "errors": errors, "rows": rows, "answerable_correct": correct,
            "abstention_correct": abstention, "per_route_correct": per_route,
            "latency_p95_ms": percentile([row["elapsed_ms"] for row in rows], 95) if rows else None,
            "peak_rss_bytes": max((r.get("peak_rss_bytes", 0) for r in reports), default=0)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.input.rglob("router-llm-shard-*.json"))]
    result = aggregate(reports)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
