"""Fail-closed aggregate and tag-level evaluation of the opt-in candidate."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from src.core.adaptive_hybrid import plan_hybrid
from src.evaluation.benchmark import RETRIEVAL_METRICS


def compare(a, b):
    left, right = a["configs"]["hybrid"], b["configs"]["hybrid"]
    before, after = left["cases"], right["cases"]
    if not before or len(before) != len(after):
        raise ValueError("Case count mismatch or empty benchmark")
    failures = []
    losses = []
    routes = Counter()
    for x, y in zip(before, after):
        if (x["id"], x["question"], x["tags"], x["expected_sources"]) != (
                y["id"], y["question"], y["tags"], y["expected_sources"]):
            raise ValueError("Different evaluation cases")
        if x.get("error") or y.get("error"):
            failures.append({"case": x["id"], "reason": "retrieval_error"})
        routes[plan_hybrid(x["question"], left["summary"]["k"]).route] += 1
        for metric in RETRIEVAL_METRICS:
            if x[metric] is None and y[metric] is None:
                continue
            if x[metric] is None or y[metric] is None:
                raise ValueError("Missing case metric")
            if not all(math.isfinite(v) for v in (x[metric], y[metric])):
                raise ValueError("Nonfinite case metric")
            if y[metric] < x[metric] - 1e-9:
                losses.append({"case": x["id"], "metric": metric,
                               "before": x[metric], "after": y[metric]})
    def check(before, after, tolerance, scope):
        for metric in RETRIEVAL_METRICS:
            x, y = before[metric], after[metric]
            if x is None and y is None and metric == "evidence_recall":
                continue
            if x is None or y is None or not all(math.isfinite(v) for v in (x, y)):
                raise ValueError("Missing or invalid aggregate metric")
            if y < x - tolerance - 1e-9:
                failures.append({"scope": scope, "metric": metric, "before": x,
                                 "after": y, "tolerance": tolerance})
    check(left["summary"], right["summary"], 0.02, "overall")
    for tag, row in left["by_tag"].items():
        if tag not in right["by_tag"] or row["cases"] != right["by_tag"][tag]["cases"]:
            raise ValueError("Tag coverage mismatch")
        if row["cases"] >= 5:
            check(row, right["by_tag"][tag], 0.05, tag)
    return {"schema": 1, "scope": "adaptive_hybrid_golden_set",
            "cases": len(before), "route_counts_at_requested_k": dict(routes),
            "baseline": left["summary"], "adaptive": right["summary"],
            "case_metric_losses": losses, "failures": failures, "passed": not failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(json.loads(args.baseline.read_text(encoding="utf-8")),
                     json.loads(args.candidate.read_text(encoding="utf-8")))
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
