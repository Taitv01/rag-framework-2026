"""Strict per-case source order and quality parity for the golden-set A/B."""
import json
import sys
from pathlib import Path

from src.evaluation.benchmark import RETRIEVAL_METRICS


def main():
    a, b = [json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]]
    left, right = a["configs"]["hybrid"], b["configs"]["hybrid"]
    cases_a, cases_b = left["cases"], right["cases"]
    keys = ("id", "retrieved_sources", "context_chars", *RETRIEVAL_METRICS)
    if len(cases_a) != len(cases_b) or not cases_a:
        raise SystemExit("Case count mismatch or empty benchmark")
    mismatches = [x["id"] for x, y in zip(cases_a, cases_b)
                  if x.get("error") or y.get("error")
                  or any(x.get(key) != y.get(key) for key in keys)]
    print(json.dumps({"cases": len(cases_a), "mismatches": mismatches,
                      "legacy": left["summary"], "postings": right["summary"]}, indent=2))
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
