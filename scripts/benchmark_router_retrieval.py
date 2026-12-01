"""Real BGE-M3 scoped retrieval A/B against the existing domain router."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from scripts.benchmark_retrieval_load import require_ci
from scripts.benchmark_real_concurrency import clear_queries
from scripts.compare_operations_challenge import evaluate, validate_fixture
from src.core.index_outbox import IndexOutboxWorker
from src.core.intelligent_retrieval_router import IntelligentRetrievalRouter
from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_domain_router import CatalogRoute, KnowledgeDomainRouter
from src.core.knowledge_rag_sink import AdvancedRAGCatalogSink
from src.evaluation.benchmark import run_retrieval_benchmark
from src.rag.advanced_rag import AdvancedRAG


FIXTURE = Path("evals/operations_vi")


def run(root):
    require_ci()
    os.environ.update(RAG_DISABLE_DOTENV="1", RAG_BM25_ENGINE="compact_prefix",
                      RAG_DOCUMENT_EMBEDDING_CACHE="on", RAG_ADAPTIVE_HYBRID="on",
                      RAG_LEXICAL_COVERAGE="on")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = validate_fixture(FIXTURE)
    paths = sorted((FIXTURE / "corpus").glob("*.md"))
    name = "router_real_" + uuid.uuid4().hex
    rag = AdvancedRAG(embedding_model="BAAI/bge-m3", embedding_device="cpu",
                      vector_store_provider="qdrant", vector_store_url="http://127.0.0.1:6333",
                      collection_name=name, transaction_journal_path=str(root / "undo.sqlite3"),
                      use_hybrid=True, use_reranking=False, use_document_cards=False,
                      use_graph=False, use_parent_context=True, use_cache=False, query_rewrite="never")
    try:
        routes = []
        for route_id, selected in (("a", paths[::2]), ("b", paths[1::2]), ("denied", [])):
            catalog = KnowledgeCatalog(root / route_id)
            sink = AdvancedRAGCatalogSink(catalog, rag)
            routes.append(CatalogRoute(route_id, catalog.catalog_id))
            for p in selected:
                catalog.put(p.name, p.read_bytes())
            if route_id == "denied":
                # A duplicate of real evidence in a forbidden namespace.
                catalog.put(paths[0].name, paths[0].read_bytes())
            expected = len(selected) or 1
            if IndexOutboxWorker(catalog, sink).drain_batch() != expected:
                raise RuntimeError("Incomplete benchmark index")
            if sink.reconcile() != {"queued": 0, "orphan_keys": []}:
                raise RuntimeError("Catalog reconciliation mismatch")
        valid = {p.name for p in paths}
        allowed = ["a", "b"]
        namespaces = {r.namespace for r in routes if r.route_id in allowed}
        wrapper = rag.embeddings.embeddings
        rows, stats = {}, {}
        for mode, cls in (("baseline", KnowledgeDomainRouter), ("candidate", IntelligentRetrievalRouter)):
            router = cls(rag, routes)
            clear_queries(wrapper)
            counter = {"calls": 0, "fallback_queries": 0, "added": 0, "underfilled": 0}
            def retrieve(question, k):
                result = router.retrieve(question, allowed_catalogs=allowed, k=k)
                if mode == "candidate":
                    d = result.diagnostics
                    counter["calls"] += d.backend_calls
                    counter["fallback_queries"] += int(d.backend_calls == 2)
                    counter["added"] += d.fallback_count
                    counter["underfilled"] += int(d.underfilled)
                else:
                    counter["calls"] += 1
                if any(doc.metadata["source_root"] not in namespaces
                       or doc.metadata["catalog_key"] not in valid for doc in result.documents):
                    raise RuntimeError("Invalid catalog citation")
                return [{"source": doc.metadata["catalog_key"], "page_content": doc.page_content}
                        for doc in result.documents]
            started = time.perf_counter()
            result = run_retrieval_benchmark(retrieve, cases, k=5)
            rows[mode] = {"configs": {"hybrid": result}}
            stats[mode] = {**counter, "wall_seconds": time.perf_counter() - started,
                           **result["summary"]}
        report = evaluate(rows["baseline"], rows["candidate"], cases)
        # Existing quality comparison includes absolute floors. Also require
        # exact labeled case coverage, no errors and bounded backend calls.
        if (any(s["errors"] or s["cases"] != len(cases) for s in stats.values())
                or not len(cases) <= stats["candidate"]["calls"] <= 2 * len(cases)):
            report["failures"].append({"reason": "error_or_call_budget"})
            report["passed"] = False
        return {"scope": "real_bge_m3_scoped_retrieval_ab", "metrics": stats, "quality": rows,
                "gate": report, "passed": report["passed"]}
    finally:
        try:
            rag.vector_store.store.client.delete_collection(name)
        finally:
            rag.close_transaction_journal()
            rag.vector_store.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require_ci()
    report = {"passed": False, "scope": "real_bge_m3_scoped_retrieval_ab"}
    try:
        with tempfile.TemporaryDirectory(prefix="router-real-") as tmp:
            report.update(run(Path(tmp)))
    finally:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "quality"}, indent=2, ensure_ascii=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
