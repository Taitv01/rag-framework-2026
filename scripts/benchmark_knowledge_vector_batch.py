"""Isolated Qdrant batch vs serial catalog indexing acceptance."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from scripts.benchmark_retrieval_load import require_ci
from scripts.benchmark_mixed_read_write import instrument_writer
from src.core.embeddings import DocumentCachedEmbeddings
from src.core.index_outbox import IndexOutboxWorker
from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_rag_sink import AdvancedRAGCatalogSink
from src.rag.advanced_rag import AdvancedRAG
from tests.fakes import HashEmbeddings


def run(size, batch_size, root):
    catalog = KnowledgeCatalog(root / "catalog")
    for i in range(size):
        catalog.put(f"doc-{i}.txt", f"Tai lieu nghien cuu so {i}".encode())
    wrapper = DocumentCachedEmbeddings(HashEmbeddings(dim=64))
    manager = SimpleNamespace(embeddings=wrapper, embed_documents=wrapper.embed_documents,
                              embed_query=wrapper.embed_query)
    name = "library_batch_" + uuid.uuid4().hex
    with patch("src.rag.advanced_rag.EmbeddingsManager", return_value=manager):
        rag = AdvancedRAG(vector_store_provider="qdrant", collection_name=name,
                          vector_store_url="http://127.0.0.1:6333",
                          transaction_journal_path=str(root / "undo.sqlite3"),
                          use_hybrid=True, use_reranking=False, use_document_cards=False,
                          use_graph=False, use_parent_context=False, use_cache=False)
    try:
        sink = AdvancedRAGCatalogSink(catalog, rag)
        worker = IndexOutboxWorker(catalog, sink)
        phases = instrument_writer(rag)
        def drain():
            count = 0
            while True:
                n = (worker.drain(limit=1000) if batch_size == 1 else
                     worker.drain_batch(limit=1000, batch_size=batch_size))
                count += n
                if not n:
                    return count
        start = time.perf_counter()
        if drain() != size:
            raise RuntimeError("Incomplete initial delivery")
        initial_seconds = time.perf_counter() - start
        if rag.vector_store.count() != size or catalog.pending_index_count():
            raise RuntimeError("Initial count mismatch")
        for i in range(20):
            catalog.put(f"doc-{i}.txt", f"Updated research {i}".encode())
        for i in range(20, 40):
            catalog.archive(f"doc-{i}.txt")
        start = time.perf_counter()
        if drain() != 40:
            raise RuntimeError("Incomplete mixed update delivery")
        update_seconds = time.perf_counter() - start
        if rag.vector_store.count() != size - 20 or rag.num_chunks != size - 20:
            raise RuntimeError("Final count mismatch")
        if sink.reconcile() != {"queued": 0, "orphan_keys": []} or catalog.pending_index_count():
            raise RuntimeError("Final reconciliation mismatch")
        for i in (0, 19, 20, 39, 40, size - 1):
            docs = rag.retrieve("research", filter={"source_root": sink.namespace, "catalog_key": f"doc-{i}.txt"})
            if 20 <= i < 40:
                if docs:
                    raise RuntimeError("Archived document still visible")
            elif len(docs) != 1 or docs[0].metadata["catalog_revision"] != (2 if i < 20 else 1):
                raise RuntimeError("Missing or stale document")
        return {"documents": size, "batch_size": batch_size, "initial_seconds": initial_seconds,
                "docs_per_second": size / initial_seconds, "update_seconds": update_seconds,
                "final_chunks": size - 20, "writer_phases": phases.report(), "passed": True}
    finally:
        try:
            rag.vector_store.store.client.delete_collection(name)
        finally:
            rag.close_transaction_journal()
            rag.vector_store.close()


def main():
    require_ci()
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, choices=(1000, 5000, 10000), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ["RAG_BM25_ENGINE"] = "compact_prefix"
    os.environ["RAG_ADAPTIVE_HYBRID"] = "on"
    os.environ["RAG_LEXICAL_COVERAGE"] = "on"
    report = {"scope": "isolated_qdrant_synthetic_embeddings", "passed": False, "results": []}
    try:
        for batch in ((1, 32) if args.documents == 1000 else (32,)):
            with tempfile.TemporaryDirectory(prefix="library-vector-") as tmp:
                report["results"].append(run(args.documents, batch, Path(tmp)))
        if args.documents == 1000:
            baseline, candidate = report["results"]
            report["initial_time_ratio"] = candidate["initial_seconds"] / baseline["initial_seconds"]
            report["passed"] = (report["initial_time_ratio"] <= 0.9
                                and candidate["writer_phases"]["_refresh_retriever"]["calls"]
                                < baseline["writer_phases"]["_refresh_retriever"]["calls"])
        else:
            report["passed"] = True
    finally:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
