"""Synthetic server-Qdrant retrieval load benchmark, isolated CI only.

No real model, LLM, external corpus or production endpoint. Each worker
creates and cleans up its own uniquely named collection on a local service.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import numpy as np
from langchain_core.documents import Document

from scripts.qdrant_transport_diagnostics import benchmark_transport, transport_metadata
from src.core.adaptive_hybrid import plan_hybrid
from src.core.embeddings import DocumentCachedEmbeddings, QueryCachedEmbeddings
from src.core.retriever import RetrieverManager
from src.core.vector_store import VectorStoreManager
from tests.fakes import HashEmbeddings

URL = "http://127.0.0.1:6333"
LEVELS = (1, 5, 10, 20)
MODES = ("legacy", "combined", "legacy_guarded", "combined_guarded")
ROUTES = ("short", "lexical", "balanced", "broad")


def require_ci():
    if os.environ.get("RAG_LOAD_TEST_ISOLATED") != "1" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Requires an isolated GitHub Actions Qdrant service")
    if os.environ.get("QDRANT_API_KEY"):
        raise RuntimeError("Never run with production credentials")


def peak_rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def run_level(retriever, cases, workers):
    def query(case):
        question, target, group = case
        start = time.perf_counter()
        try:
            docs = retriever.hybrid_search(question, k=5, filter={"group": group})
        except Exception as exc:
            # Synthetic CI only: never emit query or exception message here.
            print("RAG_LOAD_FAILURE " + json.dumps({
                "workers": workers, "route": plan_hybrid(question, 5).route,
                "elapsed_ms": (time.perf_counter()-start)*1000,
                "exception": type(exc).__name__,
                "cause": type(exc.__cause__ or exc.__context__).__name__,
            }), file=sys.stderr, flush=True)
            raise
        elapsed = (time.perf_counter() - start) * 1000
        ids = [d.metadata["source"] for d in docs]
        valid = 0 < len(docs) <= 5 and all(d.metadata["group"] == group for d in docs)
        return elapsed, target in ids, valid, plan_hybrid(question, 5).route
    # One warmup per query outside measurement; repeat the same workload at each level.
    # The existing query-vector LRU is warm for both engines.
    wall = time.perf_counter()
    cpu = time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(query, cases))
    seconds = time.perf_counter() - wall
    times = [r[0] for r in rows]
    by_route = {}
    for route in ROUTES:
        subset = [r for r in rows if r[3] == route]
        if not subset:
            raise RuntimeError("Missing route measurement")
        by_route[route] = {"queries": len(subset),
                           "target_recall_at_5": sum(r[1] for r in subset) / len(subset)}
    return {"workers": workers, "queries": len(rows), "wall_seconds": seconds,
            "by_route": by_route,
            "client_cpu_seconds": time.process_time() - cpu,
            "throughput_qps": len(rows) / seconds,
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
            "target_recall_at_5": sum(r[1] for r in rows) / len(rows),
            "invalid_results": sum(not r[2] for r in rows),
            "peak_client_rss_bytes": peak_rss()}


def worker(mode, size):
    require_ci()
    os.environ["RAG_DISABLE_DOTENV"] = "1"
    combined = mode.startswith("combined")
    guarded = mode.endswith("_guarded")
    os.environ["RAG_BM25_ENGINE"] = "compact" if combined else "legacy"
    os.environ["RAG_ADAPTIVE_HYBRID"] = "on" if combined else "off"
    os.environ["RAG_LEXICAL_COVERAGE"] = "on" if guarded else "off"
    inner = HashEmbeddings(dim=64)
    wrapped = DocumentCachedEmbeddings(inner) if combined else QueryCachedEmbeddings(inner)
    manager = SimpleNamespace(embeddings=wrapped, embed_query=wrapped.embed_query,
                              embed_documents=wrapped.embed_documents)
    name = "load_test_" + uuid.uuid4().hex
    store = VectorStoreManager("qdrant", manager, collection_name=name, url=URL)
    docs = [Document(page_content=f"mahoso{i:06d} tai lieu nghien cuu nhom {i % 100} phan loai",
                     metadata={"source": f"doc-{i}", "group": i % 100})
            for i in range(size)]
    # Distinct alphabetic tokens exercise short, lexical, balanced and broad routes.
    def alpha(i):
        letters = []
        for _ in range(5):
            letters.append(chr(97 + i % 26))
            i //= 26
        return "hoso" + "".join(letters)
    for i, doc in enumerate(docs):
        doc.page_content += " " + alpha(i)
    cases = []
    for j in range(80):
        i = (j * 7919 + 17) % size
        token = alpha(i)
        question = (token if j % 4 == 0 else f'Tim "{token}"' if j % 4 == 1
                    else f"Tai lieu nghien cuu co {token} la gi" if j % 4 == 2
                    else f"So sanh tai lieu {token} va cac tai lieu khac trong nhom")
        cases.append((question, f"doc-{i}", i % 100))
    routes = {}
    for question, _, _ in cases:
        route = plan_hybrid(question, 5).route
        routes[route] = routes.get(route, 0) + 1
    if set(routes) != {"short", "lexical", "balanced", "broad"}:
        raise RuntimeError("Missing synthetic route coverage")
    client = store.store.client
    try:
        start = time.perf_counter()
        for offset in range(0, size, 512):
            batch = docs[offset:offset+512]
            store.add_documents(batch, ids=[str(i) for i in range(offset, offset+len(batch))])
        if client.count(name, exact=True).count != size:
            raise RuntimeError("Incomplete synthetic corpus")
        ingest_seconds = time.perf_counter() - start
        start = time.perf_counter()
        retriever = RetrieverManager(store, embeddings=manager, documents=docs, use_hybrid=True)
        build_seconds = time.perf_counter() - start
        from src.core.lexical_coverage import protected_lexical_document

        # Diagnose the unchanged workload outside timed measurements.
        # Compare the filtered lexical leader with dense candidate coverage.
        diagnostics = {route: {"queries": 0, "lexical_top1_hits": 0,
                               "strong_lexical_target_hits": 0, "dense_candidate_hits": 0}
                       for route in ROUTES}
        groups = {group: np.array([i for i in range(group, size, 100)], dtype=np.intp)
                  for group in range(100)}
        for question, target, group in cases:
            plan = plan_hybrid(question, 5)
            depth = plan.candidate_k if combined else 10
            row = diagnostics[plan.route]
            row["queries"] += 1
            scores = retriever._bm25_scores(question)
            indices = groups[group]
            ranked = indices[np.argsort(scores[indices])[::-1][:2]]
            lexical = [(docs[i], scores[i]) for i in ranked]
            row["lexical_top1_hits"] += int(lexical[0][0].metadata["source"] == target)
            protected = protected_lexical_document(lexical, 5)
            row["strong_lexical_target_hits"] += int(
                protected is not None and protected.metadata["source"] == target)
            dense = store.similarity_search_with_score(question, k=depth, filter={"group": group})
            row["dense_candidate_hits"] += int(any(doc.metadata["source"] == target for doc, _ in dense))
            retriever.hybrid_search(question, k=5, filter={"group": group})
        levels = [run_level(retriever, cases, n) for n in LEVELS]
        return {"mode": mode, "documents": size, "route_counts": routes,
                "embedding": "synthetic_hash_64d", "ingest_seconds": ingest_seconds,
                "lexical_build_seconds": build_seconds, "levels": levels,
                "channel_diagnostics": diagnostics,
                "peak_client_rss_bytes": peak_rss(),
                "document_cache": wrapped.document_cache_stats() if combined else None}
    finally:
        try:
            client.delete_collection(name)
        finally:
            store.close()


def evaluate_reports(reports, size):
    """Retain the failed original comparison and require repaired candidates.

    No change to the corpus, query labels, embeddings, or original thresholds.
    The new gate is for guarded legacy vs guarded combined, with an absolute
    80% floor for BOTH engines overall and for every route. Original failures
    remain explicit in the report; they are not repaired by relabeling them.
    """
    original_failures, failures = [], []
    for mode in MODES:
        rows = reports[mode]["levels"]
        if [r["workers"] for r in rows] != list(LEVELS):
            raise ValueError("Incomplete load levels")
        for row in rows:
            if row["queries"] != 80 or set(row["by_route"]) != set(ROUTES):
                raise ValueError("Incomplete query coverage")
            if any(r["queries"] != 20 for r in row["by_route"].values()):
                raise ValueError("Incomplete route coverage")
            if row["invalid_results"]:
                failures.append({"mode": mode, "workers": row["workers"], "reason": "invalid results"})
    for a, b, c, d in zip(*(reports[mode]["levels"] for mode in MODES)):
        worker_count = a["workers"]
        x, y = a["target_recall_at_5"], b["target_recall_at_5"]
        if x < 0.8 or y < x - 0.05 - 1e-9:
            original_failures.append({"workers": worker_count, "legacy": x, "combined": y})
        for route in ("overall", *ROUTES):
            x = c["target_recall_at_5"] if route == "overall" else c["by_route"][route]["target_recall_at_5"]
            y = d["target_recall_at_5"] if route == "overall" else d["by_route"][route]["target_recall_at_5"]
            if not (0.8 <= x <= 1 and 0.8 <= y <= 1 and y >= x - 0.05 - 1e-9):
                failures.append({"workers": worker_count, "route": route, "reason": "guarded recall",
                                 "legacy_guarded": x, "combined_guarded": y})
    return {"schema": 2, "scope": "synthetic_server_qdrant_warm_query_load",
            "documents": size, "reports": reports,
            "original_comparison_passed": not original_failures,
            "original_comparison_failures": original_failures,
            "acceptance_scope": "guarded_legacy_vs_guarded_combined_only",
            "failures": failures, "passed": not failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, choices=(10000, 50000, 100000), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", choices=MODES)
    args = parser.parse_args()
    require_ci()
    if args.worker:
        # Application logging goes to stderr; only structured report on stdout.
        with benchmark_transport():
            print(json.dumps(worker(args.worker, args.documents)))
        return 0
    if not args.out:
        parser.error("--out required")
    reports = {}
    report = {"scope": "synthetic_server_qdrant_warm_query_load", "documents": args.documents,
              "passed": False, "reports": reports, "transport": transport_metadata(), "failures": []}
    try:
        for mode in MODES:
            try:
                completed = subprocess.run([sys.executable, "-m", "scripts.benchmark_retrieval_load",
                                            "--documents", str(args.documents), "--worker", mode],
                                           capture_output=True, text=True, timeout=1500)
                if completed.returncode:
                    print(completed.stderr[-8000:], file=sys.stderr)
                    diagnostics = []
                    for line in completed.stderr.splitlines():
                        if line.startswith("RAG_LOAD_FAILURE ") and len(diagnostics) < 80:
                            diagnostics.append(json.loads(line.removeprefix("RAG_LOAD_FAILURE ")))
                    report["failures"].append({"mode": mode, "reason": "worker_failed",
                                               "returncode": completed.returncode,
                                               "request_diagnostics": diagnostics})
                    raise RuntimeError("Load worker failed")
                reports[mode] = json.loads(completed.stdout.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                report["failures"].append({"mode": mode, "reason": "worker_timeout"})
                raise
        report = evaluate_reports(reports, args.documents)
        report["transport"] = transport_metadata()
    finally:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
