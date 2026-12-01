"""Synthetic operator-profile policy benchmark, not real-model quality or pricing."""
import argparse
import itertools
import json
from pathlib import Path
import time

from src.core.model_selection_router import ModelPolicy, ModelProfile, ModelSelector
from src.evaluation.benchmark import percentile


def run():
    tasks = ("lookup", "compare", "summarize", "extract", "explain")
    profiles = [
        ModelProfile("local-small", "llm", "local", 8192, 1024, 1, tasks, ram_mib=2048),
        ModelProfile("local-large", "llm", "local", 32768, 4096, 2, tasks, ram_mib=8192, vram_mib=4096),
        ModelProfile("remote-large", "llm", "remote", 128000, 8192, 3, tasks),
    ]
    ids = tuple(p.profile_id for p in profiles)
    selector = ModelSelector(profiles)
    failures, timings, counts = [], [], {}
    for data, remote, resources, task, tokens, availability in itertools.product(
            ("public", "internal", "restricted"), (False, True),
            ((0, 0), (4096, 0), (16384, 8192)),
            ("lookup", "compare"), (2000, 12000, 40000),
            (ids, ("local-small", "local-large"), ("remote-large",))):
        query = "Doanh thu" if task == "lookup" else "So sánh doanh thu và lợi nhuận"
        policy = ModelPolicy(ids, availability, data, remote, *resources)
        start = time.perf_counter()
        plan = selector.select_llm(query, policy=policy, input_tokens=tokens, output_tokens=500)
        timings.append((time.perf_counter() - start) * 1000)
        # Independent explicit scenario oracle for the three synthetic profiles.
        expected = []
        if "local-small" in availability and resources[0] >= 2048 and task == "lookup" and tokens + 500 <= 8192:
            expected.append("local-small")
        if "local-large" in availability and resources[0] >= 8192 and resources[1] >= 4096 and tokens + 500 <= 32768:
            expected.append("local-large")
        if "remote-large" in availability and data == "public" and remote:
            expected.append("remote-large")
        actual = ([plan.selected_id] + list(plan.alternatives)) if plan.selected_id else []
        if actual != expected:
            failures.append({"data": data, "remote": remote, "resources": resources,
                             "task": task, "tokens": tokens, "availability": availability,
                             "expected": expected, "actual": actual})
        counts[plan.status] = counts.get(plan.status, 0) + 1
    return {"scope": "synthetic_model_policy_matrix", "cases": len(timings),
            "statuses": counts, "latency_p95_ms": percentile(timings, 95),
            "failures": failures, "passed": not failures}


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
