"""Exhaustive small synthetic budget/eligibility matrix, no inference."""
import argparse
import itertools
import json
from pathlib import Path
import time

from src.core.budget_router import AttemptTariff, BudgetRouter, RequestBudget
from src.core.model_selection_router import ModelPolicy, ModelProfile, ModelSelector
from src.evaluation.benchmark import percentile


def run():
    tasks = ("lookup", "compare", "summarize", "extract", "explain")
    ids = ("a", "b", "c")
    selector = ModelSelector([
        ModelProfile("a", "llm", "local", 8192, 1024, 1, tasks, ram_mib=1024),
        ModelProfile("b", "llm", "local", 8192, 1024, 1, tasks, ram_mib=2048),
        ModelProfile("c", "llm", "remote", 8192, 1024, 1, tasks),
    ])
    costs = {"a": 2000, "b": 3000, "c": 4500}
    router = BudgetRouter(selector, [
        AttemptTariff("a", 1_000_000, 2_000_000, 1000),
        AttemptTariff("b", 2_000_000, 2_000_000, 1000),
        AttemptTariff("c", 3_000_000, 3_000_000, 1000)])
    failures, timings, attempts = [], [], {}
    for data, remote, available, cost, token, limit, outcome in itertools.product(
            ("public", "restricted"), (False, True), (ids, ("b", "c"), ("c",)),
            (0, 2000, 5000, 9500), (1500, 3000, 4500), (1, 3),
            ("not_dispatched", "timeout")):
        policy = ModelPolicy(ids, available, data, remote, 4096, 0)
        expected, spent = [], 0
        for model in ids:
            if model not in available or (model == "c" and (data != "public" or not remote)):
                continue
            if len(expected) >= limit or (len(expected) + 1) * 1500 > token:
                break
            if spent + costs[model] > cost:
                continue
            expected.append(model)
            spent += costs[model]
            if outcome == "timeout":
                break
        started = time.perf_counter()
        s = router.start("Doanh thu", policy=policy, budget=RequestBudget(cost, token, 600000, limit),
                         input_tokens=1000, output_tokens=500)
        actual = []
        while permit := s.reserve(policy=policy):
            actual.append(permit.profile_id)
            s.finish(permit, outcome)
        timings.append((time.perf_counter() - started) * 1000)
        state = s.snapshot()
        if (actual != expected or state["reserved_cost_microusd"] != spent
                or state["reserved_tokens"] != 1500 * len(expected)):
            failures.append({"expected": expected, "actual": actual, "state": state})
        key = str(len(actual))
        attempts[key] = attempts.get(key, 0) + 1
    return {"scope": "synthetic_budget_policy_matrix", "cases": len(timings), "attempt_counts": attempts,
            "latency_p95_ms": percentile(timings, 95), "failures": failures, "passed": not failures}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
