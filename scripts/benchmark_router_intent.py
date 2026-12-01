"""Authored intent regression; no model calls and no production data."""
import argparse
import json
from pathlib import Path
import time

from src.core.intelligent_router import classify_intent
from src.core.adaptive_hybrid import plan_hybrid
from src.evaluation.benchmark import load_golden_set, percentile


def evaluate(fixture, golden):
    cases = [json.loads(line) for line in Path(fixture).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(cases) != 32 or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Invalid intent fixture coverage")
    results, timings = [], []
    for case in cases:
        start = time.perf_counter()
        plan = classify_intent(case["query"])
        timings.append((time.perf_counter() - start) * 1000)
        task_ok = plan.task == case["task"]
        domains_ok = set(plan.domain_hints) == set(case["domains"])
        review_ok = plan.requires_review == (case["task"] == "action_request")
        results.append({"id": case["id"], "task": plan.task, "domains": list(plan.domain_hints),
                        "task_ok": task_ok, "domains_ok": domains_ok, "review_ok": review_ok})
    parity = []
    for case in load_golden_set(golden):
        plan = classify_intent(case.question)
        parity.append(plan.retrieval == plan_hybrid(case.question, 5)
                      and plan.retrieval.route in case.tags)
    if len(parity) != 32:
        raise ValueError("Invalid operations regression coverage")
    return {"scope": "authored_intent_regression", "cases": len(results),
            "task_accuracy": sum(row["task_ok"] for row in results) / len(results),
            "domain_exact_match": sum(row["domains_ok"] for row in results) / len(results),
            "review_accuracy": sum(row["review_ok"] for row in results) / len(results),
            "adaptive_parity": sum(parity), "adaptive_cases": len(parity),
            "latency_p95_ms": percentile(timings, 95),
            "passed": all(row["task_ok"] and row["domains_ok"] and row["review_ok"]
                          for row in results) and all(parity), "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate("evals/router_intent/golden.jsonl", "evals/operations_vi/golden.jsonl")
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
