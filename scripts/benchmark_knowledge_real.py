"""Real CPU BGE-M3 catalog path: serial/batch quality, indexing and lifecycle A/B."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import uuid

from scripts.benchmark_retrieval_load import require_ci
from scripts.benchmark_real_concurrency import CountedModel, clear_queries, run_level
from scripts.compare_operations_challenge import evaluate, validate_fixture
from scripts.benchmark_mixed_read_write import instrument_writer
from src.core.index_outbox import IndexOutboxWorker
from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_ingestion import ingest_document
from src.core.knowledge_rag_sink import AdvancedRAGCatalogSink
from src.rag.advanced_rag import AdvancedRAG


FIXTURE = Path("evals/operations_vi")
MODEL = "BAAI/bge-m3"
MODES = ("serial", "batch32")
EXTRA_DOCS = 256


def worker(mode):
    require_ci()
    os.environ.update(RAG_DISABLE_DOTENV="1", RAG_BM25_ENGINE="compact_prefix",
                      RAG_DOCUMENT_EMBEDDING_CACHE="on", RAG_ADAPTIVE_HYBRID="on",
                      RAG_LEXICAL_COVERAGE="on")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = validate_fixture(FIXTURE)
    paths = sorted((FIXTURE / "corpus").glob("*.md"))
    source_names = {p.stem for p in paths}
    name = "knowledge_real_" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="knowledge-real-") as tmp:
        root = Path(tmp)
        catalog = KnowledgeCatalog(root / "catalog")
        for p in paths:
            ingest_document(catalog, p.name, p.read_bytes())
        start = time.perf_counter()
        rag = AdvancedRAG(embedding_model=MODEL, embedding_device="cpu",
                          vector_store_provider="qdrant", vector_store_url="http://127.0.0.1:6333",
                          collection_name=name, transaction_journal_path=str(root / "undo.sqlite3"),
                          use_hybrid=True, use_reranking=False, use_document_cards=False,
                          use_graph=False, use_parent_context=True, use_cache=False,
                          query_rewrite="never")
        model_init_seconds = time.perf_counter() - start
        try:
            sink = AdvancedRAGCatalogSink(catalog, rag)
            outbox = IndexOutboxWorker(catalog, sink)
            phases = instrument_writer(rag)
            wrapper = rag.embeddings.embeddings
            counter = CountedModel(wrapper.inner)
            wrapper.inner = counter

            def drain(expected):
                start = time.perf_counter()
                count = 0
                while True:
                    n = (outbox.drain(limit=1000) if mode == "serial" else
                         outbox.drain_batch(limit=1000, batch_size=32))
                    count += n
                    if not n:
                        break
                if count != expected or catalog.pending_index_count() or rag.index_recovery_required:
                    raise RuntimeError("Outbox delivery or index health mismatch")
                if sink.reconcile() != {"queued": 0, "orphan_keys": []}:
                    raise RuntimeError("Reconciliation mismatch")
                return time.perf_counter() - start

            fixture_seconds = drain(len(paths))
            fixture_chunks = rag.vector_store.count()
            if fixture_chunks < len(paths) or fixture_chunks != rag.num_chunks:
                raise RuntimeError("Incomplete fixture index")

            def retrieve(question, k):
                # The evaluator expects file stems, while the real index uses
                # hashed source identities. Preserve real text and rank; map
                # only the returned citation label, never the indexed state.
                docs = rag.retrieve(question, k=k, use_hybrid=True, use_reranking=False,
                                    filter={"source_root": sink.namespace})
                result = []
                for doc in docs:
                    key = doc.metadata.get("catalog_key")
                    if not key or doc.metadata.get("source_root") != sink.namespace:
                        raise RuntimeError("Invalid citation namespace")
                    result.append({"source": key, "page_content": doc.page_content})
                return result

            retrieve("khởi động phép đo", 5)
            levels = []
            for workers in (1, 4):
                clear_queries(wrapper)
                cold = run_level(retrieve, cases, workers, counter, source_names)
                warm = run_level(retrieve, cases, workers, counter, source_names)
                for phase, expected_calls in ((cold, len(cases)), (warm, 0)):
                    if phase["invalid_results"] or phase["model_query_calls"] != expected_calls:
                        raise RuntimeError("Retrieval result or cache inference mismatch")
                levels.append({"workers": workers, "cold": cold, "warm": warm})

            # Additional distinct short Vietnamese documents exercise real
            # model ingestion; not labeled relevance fixtures.
            for i in range(EXTRA_DOCS):
                catalog.put(f"scale/{i:04d}.txt",
                            f"Biên bản kiểm tra thiết bị mã TB-{i:04d}. Kết quả đo là {i + 10} đơn vị.".encode(),
                            category="scale")
            scale_seconds = drain(EXTRA_DOCS)
            scale_chunks = rag.vector_store.count()
            if scale_chunks != fixture_chunks + EXTRA_DOCS:
                raise RuntimeError("Scale chunk mismatch")
            for i in range(8):
                catalog.put(f"scale/{i:04d}.txt",
                            f"Biên bản cập nhật thiết bị TB-{i:04d}: giá trị mới {i + 900}.".encode(),
                            category="scale")
            for i in range(8, 16):
                catalog.archive(f"scale/{i:04d}.txt")
            update_seconds = drain(16)
            if rag.vector_store.count() != scale_chunks - 8 or rag.num_chunks != scale_chunks - 8:
                raise RuntimeError("Final chunk mismatch")
            for i in (0, 7, 8, 15, 16, EXTRA_DOCS - 1):
                docs = rag.retrieve(f"TB-{i:04d}", k=5, filter={
                    "source_root": sink.namespace, "catalog_key": f"scale/{i:04d}.txt"})
                if 8 <= i < 16:
                    if docs:
                        raise RuntimeError("Archived document visible")
                elif len(docs) != 1 or docs[0].metadata["catalog_revision"] != (2 if i < 8 else 1):
                    raise RuntimeError("Missing or stale document")
                elif i < 8 and str(i + 900) not in docs[0].page_content:
                    raise RuntimeError("Stale content")
            return {"mode": mode, "model": MODEL, "device": "cpu",
                    "fixture_documents": len(paths), "fixture_chunks": fixture_chunks,
                    "model_init_seconds": model_init_seconds, "fixture_index_seconds": fixture_seconds,
                    "scale_documents": EXTRA_DOCS, "scale_seconds": scale_seconds,
                    "scale_docs_per_second": EXTRA_DOCS / scale_seconds,
                    "mixed_update_seconds": update_seconds, "final_chunks": rag.num_chunks,
                    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    "embedding_cache": wrapper.document_cache_stats(),
                    "writer_phases": phases.report(), "levels": levels}
        finally:
            try:
                rag.vector_store.store.client.delete_collection(name)
            finally:
                rag.close_transaction_journal()
                rag.vector_store.close()


def gate(rows, cases):
    failures = []
    comparisons = []
    baseline = rows["serial"]["levels"][0]["cold"]["quality"]
    for mode in MODES:
        for level in rows[mode]["levels"]:
            for phase in ("cold", "warm"):
                result = evaluate(baseline, level[phase]["quality"], cases)
                comparisons.append({"mode": mode, "workers": level["workers"], "phase": phase,
                                    "passed": result["passed"], "failures": result["failures"]})
                if not result["passed"]:
                    failures.append({"mode": mode, "workers": level["workers"], "phase": phase,
                                     "reason": "quality_gate"})
    if rows["serial"]["final_chunks"] != rows["batch32"]["final_chunks"]:
        failures.append({"reason": "final_chunk_parity"})
    if rows["batch32"]["writer_phases"]["_refresh_retriever"]["calls"] >= rows["serial"]["writer_phases"]["_refresh_retriever"]["calls"]:
        failures.append({"reason": "refresh_count"})
    return {"passed": not failures, "failures": failures, "comparisons": comparisons}


def main():
    require_ci()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=MODES)
    args = parser.parse_args()
    if args.worker:
        args.out.write_text(json.dumps(worker(args.worker), indent=2, allow_nan=False), encoding="utf-8")
        return 0
    report = {"scope": "real_bge_m3_catalog_serial_batch", "passed": False, "engines": {}}
    try:
        with tempfile.TemporaryDirectory(prefix="knowledge-real-ab-") as tmp:
            for mode in MODES:
                path = Path(tmp) / (mode + ".json")
                child = subprocess.run([sys.executable, "-m", "scripts.benchmark_knowledge_real",
                                        "--worker", mode, "--out", str(path)], check=False)
                if child.returncode:
                    report["failed_worker"] = mode
                    return 1
                report["engines"][mode] = json.loads(path.read_text(encoding="utf-8"))
        report.update(gate(report["engines"], validate_fixture(FIXTURE)))
        report["scale_time_ratio"] = (report["engines"]["batch32"]["scale_seconds"] /
                                      report["engines"]["serial"]["scale_seconds"])
        return int(not report["passed"])
    finally:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"scope": report["scope"], "passed": report["passed"],
                          "failures": report.get("failures", []),
                          "failed_worker": report.get("failed_worker"),
                          "scale_time_ratio": report.get("scale_time_ratio"),
                          "engines": {mode: {**{k: v for k, v in row.items() if k != "levels"},
                              "levels": [{"workers": level["workers"], **{
                                  phase: {**{k: v for k, v in level[phase].items() if k != "quality"},
                                          "quality_summary": level[phase]["quality"]["configs"]["hybrid"]["summary"]}
                                  for phase in ("cold", "warm")}} for level in row["levels"]]}
                              for mode, row in report["engines"].items()}}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
