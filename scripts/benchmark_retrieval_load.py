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

from src.core.adaptive_hybrid import plan_hybrid
from src.core.embeddings import DocumentCachedEmbeddings, QueryCachedEmbeddings
from src.core.retriever import RetrieverManager
from src.core.vector_store import VectorStoreManager
from tests.fakes import HashEmbeddings

URL = "http://127.0.0.1:6333"
LEVELS = (1, 5, 10, 20)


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
        docs = retriever.hybrid_search(question, k=5, filter={"group": group})
        elapsed = (time.perf_counter() - start) * 1000
        ids = [d.metadata["source"] for d in docs]
        valid = 0 < len(docs) <= 5 and all(d.metadata["group"] == group for d in docs)
        return elapsed, target in ids, valid
    # One warmup per query outside measurement; repeat the same workload at each level.
    # The existing query-vector LRU is warm for both engines.
    wall = time.perf_counter()
    cpu = time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(query, cases))
    seconds = time.perf_counter() - wall
    times = [r[0] for r in rows]
    return {"workers": workers, "queries": len(rows), "wall_seconds": seconds,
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
    os.environ["RAG_BM25_ENGINE"] = "compact" if mode == "combined" else "legacy"
    os.environ["RAG_ADAPTIVE_HYBRID"] = "on" if mode == "combined" else "off"
    inner = HashEmbeddings(dim=64)
    wrapped = DocumentCachedEmbeddings(inner) if mode == "combined" else QueryCachedEmbeddings(inner)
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
        for question, _, group in cases:
            retriever.hybrid_search(question, k=5, filter={"group": group})
        levels = [run_level(retriever, cases, n) for n in LEVELS]
        return {"mode": mode, "documents": size, "route_counts": routes,
                "embedding": "synthetic_hash_64d", "ingest_seconds": ingest_seconds,
                "lexical_build_seconds": build_seconds, "levels": levels,
                "peak_client_rss_bytes": peak_rss(),
                "document_cache": wrapped.document_cache_stats() if mode == "combined" else None}
    finally:
        try:
            client.delete_collection(name)
        finally:
            store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, choices=(10000, 50000, 100000), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", choices=("legacy", "combined"))
    args = parser.parse_args()
    require_ci()
    if args.worker:
        # Application logging goes to stderr; only structured report on stdout.
        print(json.dumps(worker(args.worker, args.documents)))
        return 0
    if not args.out:
        parser.error("--out required")
    reports = {}
    for mode in ("legacy", "combined"):
        completed = subprocess.run([sys.executable, "-m", "scripts.benchmark_retrieval_load",
                                    "--documents", str(args.documents), "--worker", mode],
                                   capture_output=True, text=True, timeout=1500)
        if completed.returncode:
            print(completed.stderr[-8000:], file=sys.stderr)
            raise RuntimeError("Load worker failed")
        reports[mode] = json.loads(completed.stdout.strip().splitlines()[-1])
    # The result gate protects filters and coverage relative to the reference.
    # Approximate Qdrant ranking need not be bit-identical across collections.
    errors = []
    for a, b in zip(reports["legacy"]["levels"], reports["combined"]["levels"]):
        if a["invalid_results"] or b["invalid_results"]:
            errors.append({"workers": a["workers"], "reason": "invalid result or filter"})
        if a["target_recall_at_5"] < 0.8 or b["target_recall_at_5"] < a["target_recall_at_5"] - 0.05:
            errors.append({"workers": a["workers"], "reason": "synthetic target recall"})
    report = {"schema": 1, "scope": "synthetic_server_qdrant_warm_query_load",
              "documents": args.documents, "reports": reports,
              "failures": errors, "passed": not errors}
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
