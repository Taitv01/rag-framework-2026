"""Separate Vietnamese operations quality gate; no production promotion."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from scripts.compare_adaptive_hybrid import compare
from src.core.adaptive_hybrid import plan_hybrid
from src.evaluation.benchmark import load_golden_set, normalize_text

ROUTES = ("short", "lexical", "balanced", "broad")


def validate_fixture(eval_dir):
    cases = load_golden_set(eval_dir / "golden.jsonl")
    texts = {p.stem: normalize_text(p.read_text(encoding="utf-8"))
             for p in (eval_dir / "corpus").glob("*.md")}
    counts = Counter()
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    for case in cases:
        route = plan_hybrid(case.question, 5).route
        if route not in case.tags or route not in ROUTES:
            raise ValueError("Unexpected query route: " + case.id)
        if not case.sources or not case.evidence or not set(case.sources) <= texts.keys():
            raise ValueError("Missing source or evidence: " + case.id)
        for phrase in case.evidence:
            if not any(normalize_text(phrase) in texts[src] for src in case.sources):
                raise ValueError("Missing labeled evidence: " + case.id)
        counts[route] += 1
    if counts != dict.fromkeys(ROUTES, 8) or len(texts) != 24:
        raise ValueError("Unexpected challenge fixture coverage")
    return cases


def evaluate(a, b, cases):
    report = compare(a, b)
    expected = [(c.id, c.question, c.sources, c.tags) for c in cases]
    failures = list(report["failures"])
    for name, source in (("legacy", a), ("guarded", b)):
        hybrid = source["configs"]["hybrid"]
        if hybrid["summary"]["k"] != 5:
            raise ValueError("Expected k=5")
        actual = [(r["id"], r["question"], r["expected_sources"], r["tags"])
                  for r in hybrid["cases"]]
        if actual != expected:
            raise ValueError("Report does not match challenge fixture")
        # Absolute floors prevent two similarly poor systems from passing on
        # relative parity. Thresholds are fixed before the first benchmark.
        for scope, row in [("overall", hybrid["summary"])] + [
                (route, hybrid["by_tag"][route]) for route in ROUTES]:
            for metric, floor in (("recall_at_k", 0.8), ("evidence_recall", 0.75)):
                value = row.get(metric)
                if value is None or not math.isfinite(value) or value < floor:
                    failures.append({"engine": name, "scope": scope,
                                     "metric": metric, "value": value, "floor": floor})
    report.update(scope="authored_vietnamese_operations_challenge",
                  failures=failures, passed=not failures,
                  floors={"recall_at_k": 0.8, "evidence_recall": 0.75})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--eval-dir", type=Path, default=Path("evals/operations_vi"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = validate_fixture(args.eval_dir)
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate))
    report = evaluate(a, b, cases)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
