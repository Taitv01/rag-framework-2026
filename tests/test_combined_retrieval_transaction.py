"""Real Qdrant server, synthetic embeddings, combined candidates and rollback."""
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event
from types import SimpleNamespace
import uuid

import pytest

from src.core.embeddings import DocumentCachedEmbeddings, QueryCachedEmbeddings
from src.rag.advanced_rag import AdvancedRAG
from tests.fakes import HashEmbeddings


@pytest.mark.skipif(not os.getenv("QDRANT_TEST_URL"), reason="requires isolated Qdrant CI service")
@pytest.mark.parametrize("engine", ["legacy", "compact", "compact_prefix"])
def test_readers_wait_for_failed_and_committed_write(monkeypatch, tmp_path, engine):
    combined = engine != "legacy"
    monkeypatch.setenv("RAG_BM25_ENGINE", engine)
    monkeypatch.setenv("RAG_ADAPTIVE_HYBRID", "on" if combined else "off")
    inner = HashEmbeddings(dim=64)
    wrapper = DocumentCachedEmbeddings(inner) if combined else QueryCachedEmbeddings(inner)
    manager = SimpleNamespace(embeddings=wrapper, embed_documents=wrapper.embed_documents,
                              embed_query=wrapper.embed_query)
    monkeypatch.setattr("src.rag.advanced_rag.EmbeddingsManager", lambda **_: manager)
    name = "combined_test_" + uuid.uuid4().hex
    rag = AdvancedRAG(vector_store_provider="qdrant", collection_name=name,
                      vector_store_url=os.environ["QDRANT_TEST_URL"],
                      transaction_journal_path=str(tmp_path / "undo.sqlite3"),
                      use_reranking=False, use_document_cards=False, use_graph=False,
                      use_parent_context=False, use_cache=False)
    client = rag.vector_store.store.client
    try:
        rag.add_texts(["Thạch Sanh dùng búa.", "Tấm chăm sóc cá bống."],
                      [{"source": "story-a", "group": "a"}, {"source": "story-b", "group": "b"}])
        def read_a():
            return rag.retrieve("Thạch Sanh", k=2, filter={"group": "a"})
        before = read_a()
        assert before and all(d.metadata["group"] == "a" for d in before)
        count = client.count(name, exact=True).count
        original = rag.vector_store.delete
        reached, release, reading = Event(), Event(), Event()
        def broken(*args, **kwargs):
            original(*args, **kwargs)
            reached.set()
            if not release.wait(20):
                raise RuntimeError("test synchronization timeout")
            raise RuntimeError("injected after durable deletion")
        def reader():
            reading.set()
            return read_a()
        with monkeypatch.context() as patch:
            patch.setattr(rag.vector_store, "delete", broken)
            with ThreadPoolExecutor(max_workers=2) as pool:
                writer = pool.submit(rag.delete_documents, {"group": "a"})
                try:
                    assert reached.wait(20)
                    pending = pool.submit(reader)
                    assert reading.wait(20)
                    assert not pending.done()
                finally:
                    release.set()
                with pytest.raises(RuntimeError, match="injected"):
                    writer.result(timeout=20)
                restored = pending.result(timeout=20)
        assert [d.page_content for d in restored] == [d.page_content for d in before]
        assert client.count(name, exact=True).count == count
        assert not rag.index_recovery_required
        # Concurrent reads of stable committed state must not leak across filters.
        with ThreadPoolExecutor(max_workers=5) as pool:
            rows = list(pool.map(lambda _: read_a(), range(20)))
        assert all([d.page_content for d in row] == [d.page_content for d in before] for row in rows)
        assert rag.delete_documents({"group": "a"}) > 0
        assert read_a() == []
        assert rag.retrieve("Tấm", k=2, filter={"group": "b"})
        if combined:
            assert wrapper.document_cache_stats()["entries"] > 0
    finally:
        try:
            client.delete_collection(name)
        finally:
            rag.close_transaction_journal()
            rag.vector_store.close()
