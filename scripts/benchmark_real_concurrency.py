"""Real CPU BGE-M3 and isolated server Qdrant concurrency A/B."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from scripts.benchmark_retrieval_load import require_ci
from scripts.compare_operations_challenge import evaluate, validate_fixture
from src.evaluation.benchmark import percentile, run_retrieval_benchmark, source_key

LEVELS = (1, 4, 8)
MODES = ("legacy", "guarded")
FIXTURE = Path("evals/operations_vi")


class CountedModel:
    """Count actual model calls without serializing inference."""
    def __init__(self, inner):
        self.inner = inner
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.calls = self.active = self.peak_active = 0

    def embed_query(self, text):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
        try:
            return self.inner.embed_query(text)
        finally:
            with self.lock:
                self.active -= 1

    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def clear_queries(wrapper):
    # All readers must have joined before clearing the query LRU.
    with wrapper._lock:
        wrapper._queries.clear()


def run_level(retrieve, cases, workers, counter, valid_sources):
    if len({c.question for c in cases}) != len(cases):
        raise ValueError("Expected unique query strings")
    counter.reset()

    def run(case, submitted):
        started = time.perf_counter()
        try:
            docs = list(retrieve(case.question, 5))
            invalid = not 0 < len(docs) <= 5 or any(
                source_key(doc) not in valid_sources for doc in docs)
            error = None
        except Exception as exc:
            docs, invalid, error = [], True, type(exc).__name__
        finished = time.perf_counter()
        return docs, invalid, error, (finished-started)*1000, (finished-submitted)*1000

    wall, cpu = time.perf_counter(), time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [future.result() for future in [
            pool.submit(run, case, time.perf_counter()) for case in cases]]
    elapsed, cpu_elapsed = time.perf_counter()-wall, time.process_time()-cpu
    lookup = {c.question: r[0] for c, r in zip(cases, results)}
    quality = run_retrieval_benchmark(lambda q, k: lookup[q], cases, k=5)
    service, end = [r[3] for r in results], [r[4] for r in results]
    for row, result in zip(quality["cases"], results):
        row.update(error=result[2], latency_ms=result[3], submission_latency_ms=result[4])
    quality["summary"].update(errors=sum(r[2] is not None for r in results),
                              latency_p50_ms=percentile(service, 50),
                              latency_p95_ms=percentile(service, 95))
    return {"workers": workers, "requests": len(cases), "wall_seconds": elapsed,
            "cpu_seconds": cpu_elapsed, "throughput_qps": len(cases)/elapsed,
            "service_p50_ms": percentile(service, 50), "service_p95_ms": percentile(service, 95),
            "service_p99_ms": percentile(service, 99), "submission_p95_ms": percentile(end, 95),
            "submission_p99_ms": percentile(end, 99), "invalid_results": sum(r[1] for r in results),
            "model_query_calls": counter.calls, "peak_active_model_calls": counter.peak_active,
            "peak_client_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            "quality": {"configs": {"hybrid": quality}}}


def worker(mode):
    require_ci()
    os.environ.update(RAG_DISABLE_DOTENV="1", RAG_BM25_ENGINE="compact" if mode == "guarded" else "legacy",
                      RAG_DOCUMENT_EMBEDDING_CACHE="on" if mode == "guarded" else "off",
                      RAG_ADAPTIVE_HYBRID="on" if mode == "guarded" else "off",
                      RAG_LEXICAL_COVERAGE="on" if mode == "guarded" else "off")
    import torch
    from src.rag.advanced_rag import AdvancedRAG

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = validate_fixture(FIXTURE)
    sources = {p.stem for p in (FIXTURE / "corpus").glob("*.md")}
    name = "real_load_" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="real-load-") as tmp:
        rag = AdvancedRAG(embedding_model="BAAI/bge-m3", embedding_device="cpu",
                          vector_store_provider="qdrant", vector_store_url="http://127.0.0.1:6333",
                          collection_name=name, use_hybrid=True, use_reranking=False,
                          use_document_cards=False, use_graph=False, use_cache=False,
                          use_parent_context=True, query_rewrite="never",
                          transaction_journal_path=str(Path(tmp) / "journal.sqlite3"))
        client = rag.vector_store.store.client
        try:
            start = time.perf_counter()
            rag.add_documents(FIXTURE / "corpus")
            index_seconds = time.perf_counter()-start
            if rag.num_documents != len(sources) or rag.num_chunks < len(sources):
                raise RuntimeError("Incomplete corpus")
            wrapper = rag.embeddings.embeddings
            counter = CountedModel(wrapper.inner)
            wrapper.inner = counter

            def retrieve(q, k):
                return rag.retrieve(q, k=k, use_hybrid=True, use_reranking=False)

            retrieve("khởi động phép đo", 5)
            levels = []
            for workers in LEVELS:
                clear_queries(wrapper)
                cold = run_level(retrieve, cases, workers, counter, sources)
                warm = run_level(retrieve, cases, workers, counter, sources)
                levels.append({"workers": workers, "cold": cold, "warm": warm})
            return {"mode": mode, "model": "BAAI/bge-m3", "device": "cpu",
                    "documents": rag.num_documents, "chunks": rag.num_chunks,
                    "index_seconds": index_seconds, "levels": levels}
        finally:
            try:
                client.delete_collection(name)
            finally:
                rag.close_transaction_journal()
                rag.vector_store.close()


def gate(rows, cases):
    failures, comparisons = [], []
    if set(rows) != set(MODES):
        raise ValueError("Missing benchmark mode")
    for mode in MODES:
        if [row["workers"] for row in rows[mode]["levels"]] != list(LEVELS):
            raise ValueError("Incomplete concurrency levels")
    baseline = rows["legacy"]["levels"][0]["cold"]["quality"]
    for mode in MODES:
        for level in rows[mode]["levels"]:
            workers = level["workers"]
            for phase in ("cold", "warm"):
                row = level[phase]
                scope = {"mode": mode, "workers": workers, "phase": phase}
                expected = len(cases) if phase == "cold" else 0
                if (row["workers"] != workers or row["requests"] != len(cases)
                        or row["invalid_results"] != 0 or row["model_query_calls"] != expected):
                    failures.append({**scope, "reason": "coverage_or_inference_or_result_integrity"})
                if not all(math.isfinite(row[key]) and row[key] > 0 for key in
                           ("wall_seconds", "throughput_qps", "service_p95_ms", "submission_p95_ms")):
                    failures.append({**scope, "reason": "invalid_timing"})
                result = evaluate(baseline, row["quality"], cases)
                comparisons.append({**scope, "passed": result["passed"],
                                    "failures": result["failures"],
                                    "case_metric_losses": result["case_metric_losses"]})
                if not result["passed"]:
                    failures.append({**scope, "reason": "quality_gate"})
    return {"passed": not failures, "failures": failures, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=MODES)
    args = parser.parse_args()
    require_ci()
    if args.worker:
        args.out.write_text(json.dumps(worker(args.worker), indent=2, allow_nan=False),
                            encoding="utf-8")
        return 0
    rows = {}
    with tempfile.TemporaryDirectory(prefix="real-ab-") as tmp:
        for mode in MODES:
            path = Path(tmp) / (mode + ".json")
            result = subprocess.run([sys.executable, "-m", "scripts.benchmark_real_concurrency",
                                     "--worker", mode, "--out", str(path)], check=False)
            if result.returncode != 0:
                args.out.write_text(json.dumps({"passed": False, "failed_worker": mode,
                    "returncode": result.returncode, "engines": rows}, indent=2), encoding="utf-8")
                return 1
            rows[mode] = json.loads(path.read_text(encoding="utf-8"))
    report = {"schema": 1, "scope": "real_bge_m3_server_concurrency",
              "engines": rows, **gate(rows, validate_fixture(FIXTURE))}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"scope": report["scope"], "passed": report["passed"],
                      "failures": report["failures"], "engines": {
                          mode: [{"workers": level["workers"], **{
                              phase: {k: v for k, v in level[phase].items() if k != "quality"}
                              for phase in ("cold", "warm")}}
                              for level in data["levels"]]
                          for mode, data in rows.items()}}, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
