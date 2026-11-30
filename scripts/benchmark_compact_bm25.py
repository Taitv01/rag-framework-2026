"""Isolated process RSS, build/refresh and exact ranking A/B/C benchmark."""
import argparse
import hashlib
import json
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rank_bm25 import BM25Okapi

from src.core.compact_bm25 import CompactBM25, frequency_corpus
from src.core.sparse_bm25 import PostingsBM25, tokenize_corpus


def rss_bytes():
    # Linux ru_maxrss is KiB; macOS reports bytes.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def worker(engine, size, queries, changed):
    rng = random.Random(2026)
    vocab = [f"term{i}" for i in range(4000)]
    docs = [SimpleNamespace(page_content=" ".join(rng.choice(vocab) for _ in range(48)))
            for _ in range(size)]
    questions = [[rng.choice(vocab) for _ in range(5)] for _ in range(queries)]
    cache = None

    def build(rows, previous):
        if engine == "legacy":
            corpus = [d.page_content.split() for d in rows]
            return BM25Okapi(corpus), None, {"hits": 0, "misses": len(rows)}
        if engine == "postings":
            corpus, _, cache, stats = tokenize_corpus(rows, str.split, str.split, previous)
            return PostingsBM25(corpus), cache, stats
        corpus, _, cache, stats = frequency_corpus(rows, str.split, str.split, previous)
        return CompactBM25.from_frequencies(corpus), cache, stats

    def score(index):
        digest = hashlib.sha256()
        timings = []
        index.get_scores(questions[0])
        for query in questions:
            start = time.perf_counter()
            scores = index.get_scores(query)
            top = np.argsort(scores)[::-1][:10]
            timings.append((time.perf_counter() - start) * 1000)
            digest.update(np.asarray(scores, dtype="<f8").tobytes())
            digest.update(np.asarray(top, dtype="<i8").tobytes())
        return {"p50_ms": float(np.percentile(timings, 50)),
                "p95_ms": float(np.percentile(timings, 95)), "digest": digest.hexdigest()}

    before = rss_bytes()
    start = time.perf_counter()
    old, cache, stats = build(docs, cache)
    initial = {"seconds": time.perf_counter() - start, "stats": stats,
               "peak_rss_bytes": rss_bytes(), **score(old)}
    # Keep previous generation alive during refresh, as in AdvancedRAG.
    # Replace 1%, remove another 1%, insert 1%; reorder remaining rows.
    updated = docs[changed:] + [
        SimpleNamespace(page_content=" ".join(rng.choice(vocab) for _ in range(48)))
        for _ in range(changed)]
    updated = updated[changed:] + [
        SimpleNamespace(page_content=" ".join(rng.choice(vocab) for _ in range(48)))
        for _ in range(changed)]
    start = time.perf_counter()
    new, new_cache, stats = build(updated, cache)
    refresh = {"seconds": time.perf_counter() - start, "stats": stats,
               "peak_rss_bytes": rss_bytes(), **score(new)}
    # Old generation must be unchanged even after refresh.
    if score(old)["digest"] != initial["digest"]:
        raise RuntimeError("Previous generation mutated")
    if new_cache is not None and len(new_cache) != len(set(d.page_content for d in updated)):
        raise RuntimeError("Stale cache keys")
    return {"engine": engine, "baseline_peak_rss_bytes": before,
            "initial": initial, "refresh": refresh, "final_peak_rss_bytes": rss_bytes(),
            "posting_buffer_bytes": getattr(new, "posting_buffer_bytes", None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--documents", type=int, default=20000)
    parser.add_argument("--queries", type=int, default=80)
    parser.add_argument("--worker", choices=("legacy", "postings", "compact"))
    args = parser.parse_args()
    if args.documents < 100 or args.queries < 1:
        parser.error("At least 100 documents and one query required")
    changed = max(1, args.documents // 100)
    if args.worker:
        print(json.dumps(worker(args.worker, args.documents, args.queries, changed)))
        return 0
    if not args.out:
        parser.error("--out is required")
    rows = {}
    for engine in ("legacy", "postings", "compact"):
        result = subprocess.run([sys.executable, "-m", "scripts.benchmark_compact_bm25",
                                 "--worker", engine, "--documents", str(args.documents),
                                 "--queries", str(args.queries)],
                                check=True, capture_output=True, text=True)
        rows[engine] = json.loads(result.stdout)
    parity = all(rows[name][phase]["digest"] == rows["legacy"][phase]["digest"]
                 for name in ("postings", "compact") for phase in ("initial", "refresh"))
    reuse = rows["compact"]["refresh"]["stats"] == {
        "hits": args.documents - 2 * changed, "misses": 2 * changed}
    report = {"schema": 1, "scope": "synthetic_bm25_refresh_isolated_process",
              "documents": args.documents, "queries": args.queries,
              "changed_or_replaced_rows": 2 * changed, "exact_score_and_top10_parity": parity,
              "expected_frequency_reuse": reuse, "engines": rows}
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(not (parity and reuse))


if __name__ == "__main__":
    raise SystemExit(main())
