"""Isolated synthetic mixed read/write acceptance using the actual RAG transaction API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import numpy as np

from scripts.benchmark_retrieval_load import require_ci
from src.core.embeddings import DocumentCachedEmbeddings, QueryCachedEmbeddings
from src.rag.advanced_rag import AdvancedRAG
from tests.fakes import HashEmbeddings


def run(size, mode):
    require_ci()
    guarded = mode == "guarded"
    os.environ.update(RAG_BM25_ENGINE="compact" if guarded else "legacy",
                      RAG_ADAPTIVE_HYBRID="on" if guarded else "off",
                      RAG_LEXICAL_COVERAGE="on")
    inner = HashEmbeddings(dim=64)
    wrapper = DocumentCachedEmbeddings(inner) if guarded else QueryCachedEmbeddings(inner)
    manager = SimpleNamespace(embeddings=wrapper, embed_documents=wrapper.embed_documents,
                              embed_query=wrapper.embed_query)
    name = "mixed_" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as tmp:
        with patch("src.rag.advanced_rag.EmbeddingsManager", return_value=manager):
            rag = AdvancedRAG(vector_store_provider="qdrant",
                              vector_store_url="http://127.0.0.1:6333",
                              collection_name=name, transaction_journal_path=str(Path(tmp)/"undo.sqlite3"),
                              use_hybrid=True, use_reranking=False, use_document_cards=False,
                              use_graph=False, use_parent_context=False, use_cache=False)
        client = rag.vector_store.store.client
        try:
            start = time.perf_counter()
            rag.add_texts([f"Tai lieu nghien cuu ma {i}" for i in range(size)],
                          [{"source": f"base-{i}", "group": "base"} for i in range(size)])
            if rag.num_chunks != size or client.count(name, exact=True).count != size:
                raise RuntimeError("Incomplete initial corpus")
            ingest = time.perf_counter()-start
            path = Path(tmp)/"mutable.txt"
            def read(i):
                start = time.perf_counter()
                source = f"base-{i % size}"
                docs = rag.retrieve(f"Tai lieu nghien cuu ma {i % size}", k=5,
                                    filter={"source": source})
                if not docs or any(d.metadata.get("source") != source for d in docs):
                    raise RuntimeError("Missing or cross-source read")
                return (time.perf_counter()-start)*1000

            def write():
                timings = []
                for version in range(3):
                    start = time.perf_counter()
                    path.write_text(f"Tai lieu cap nhat version {version}", encoding="utf-8")
                    rag.add_files({"mutable.txt": path}, source_root="mixed")
                    docs = rag.retrieve("Tai lieu cap nhat", k=5, filter={"source": "mixed/mutable.txt"})
                    if len(docs) != 1 or f"version {version}" not in docs[0].page_content:
                        raise RuntimeError("Stale or duplicate committed version")
                    timings.append((time.perf_counter()-start)*1000)
                if rag.delete_documents({"source": "mixed/mutable.txt"}) != 1:
                    raise RuntimeError("Delete mismatch")
                if rag.retrieve("Tai lieu cap nhat", k=5, filter={"source": "mixed/mutable.txt"}):
                    raise RuntimeError("Deleted document still visible")
                return timings

            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=5) as pool:
                writer = pool.submit(write)
                readers = [pool.submit(read, i*7919) for i in range(80)]
                reads = [f.result() for f in readers]
                writes = writer.result()
            elapsed = time.perf_counter()-start
            if rag.num_chunks != size or client.count(name, exact=True).count != size or rag.index_recovery_required:
                raise RuntimeError("Final index integrity mismatch")
            return {"mode": mode, "chunks": size, "reads": len(reads), "upserts": len(writes),
                    "deletes": 1, "ingest_seconds": ingest, "wall_seconds": elapsed,
                    "read_p95_ms": float(np.percentile(reads, 95)),
                    "write_and_verify_p95_ms": float(np.percentile(writes, 95)),
                    "passed": True}
        finally:
            try:
                client.delete_collection(name)
            finally:
                rag.close_transaction_journal()
                rag.vector_store.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, choices=(10000, 50000, 100000), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require_ci()
    report = {"scope": "synthetic_mixed_transaction_smoke", "passed": False, "rows": []}
    try:
        for mode in ("legacy", "guarded"):
            report["rows"].append(run(args.documents, mode))
        report["passed"] = True
    finally:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
