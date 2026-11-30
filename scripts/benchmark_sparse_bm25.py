"""Same-process synthetic BM25 A/B; no model downloads or network."""
import argparse
import json
import random
import time
import tracemalloc
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.core.sparse_bm25 import PostingsBM25


def measure_build(factory, corpus):
    tracemalloc.start()
    start = time.perf_counter()
    index = factory(corpus)
    seconds = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return index, {"build_seconds": seconds, "python_traced_peak_bytes": peak}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=20000)
    parser.add_argument("--queries", type=int, default=80)
    args = parser.parse_args()
    rng = random.Random(2026)
    vocab = [f"term{i}" for i in range(4000)]
    corpus = [[rng.choice(vocab) for _ in range(48)] for _ in range(args.documents)]
    queries = [[rng.choice(vocab) for _ in range(5)] for _ in range(args.queries)]
    legacy, a = measure_build(BM25Okapi, corpus)
    candidate, b = measure_build(PostingsBM25, corpus)
    times = {"legacy": [], "postings": []}
    mismatches = 0
    # Warm both paths. Alternate A/B and B/A to reduce order bias.
    for index in (legacy, candidate):
        index.get_scores(queries[0])
    for i, query in enumerate(queries):
        outputs = {}
        engines = [("legacy", legacy), ("postings", candidate)]
        if i % 2:
            engines.reverse()
        for name, index in engines:
            start = time.perf_counter()
            scores = index.get_scores(query)
            top = np.argsort(scores)[::-1][:10]
            times[name].append((time.perf_counter() - start) * 1000)
            outputs[name] = (scores, top)
        if not (np.array_equal(outputs["legacy"][0], outputs["postings"][0])
                and np.array_equal(outputs["legacy"][1], outputs["postings"][1])):
            mismatches += 1
    for name, row in (("legacy", a), ("postings", b)):
        row.update(p50_ms=float(np.percentile(times[name], 50)),
                   p95_ms=float(np.percentile(times[name], 95)))
    report = {"schema": 1, "scope": "synthetic_bm25_only", "documents": args.documents,
              "queries": args.queries, "score_or_top10_mismatches": mismatches,
              "legacy": a, "postings": b}
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    # Correctness is a hard gate. Timing and memory are reported, not flaky CI thresholds.
    return int(mismatches != 0)


if __name__ == "__main__":
    raise SystemExit(main())
