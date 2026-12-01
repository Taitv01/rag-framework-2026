"""End-to-end catalog -> outbox -> actual isolated Qdrant -> BM25."""
import os
from types import SimpleNamespace
import uuid

import pytest

from src.core.embeddings import DocumentCachedEmbeddings
from src.core.index_outbox import IndexOutboxWorker
from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_rag_sink import AdvancedRAGCatalogSink
from src.rag.advanced_rag import AdvancedRAG
from tests.fakes import HashEmbeddings


@pytest.fixture
def indexed_catalog(monkeypatch, tmp_path):
    url = os.getenv("QDRANT_TEST_URL")
    if not url:
        if os.getenv("RAG_REQUIRE_LIBRARY_QDRANT") == "1":
            pytest.fail("Qdrant acceptance service is required")
        pytest.skip("requires isolated Qdrant service")
    monkeypatch.setenv("RAG_BM25_ENGINE", "compact_prefix")
    wrapper = DocumentCachedEmbeddings(HashEmbeddings(dim=64))
    manager = SimpleNamespace(embeddings=wrapper, embed_documents=wrapper.embed_documents,
                              embed_query=wrapper.embed_query)
    monkeypatch.setattr("src.rag.advanced_rag.EmbeddingsManager", lambda **_: manager)
    name = "knowledge_test_" + uuid.uuid4().hex
    rag = AdvancedRAG(vector_store_provider="qdrant", collection_name=name, vector_store_url=url,
                      transaction_journal_path=str(tmp_path / "undo.sqlite3"),
                      use_hybrid=True, use_reranking=False, use_document_cards=False, use_graph=False,
                      use_parent_context=False, use_cache=False)
    catalog = KnowledgeCatalog(tmp_path / "catalog")
    sink = AdvancedRAGCatalogSink(catalog, rag)
    try:
        yield catalog, sink, rag
    finally:
        try:
            rag.vector_store.store.client.delete_collection(name)
        finally:
            rag.close_transaction_journal()
            rag.vector_store.close()


def test_update_replay_archive_and_reconciliation(indexed_catalog, monkeypatch):
    catalog, sink, rag = indexed_catalog
    worker = IndexOutboxWorker(catalog, sink)
    key = "finance/report.txt"
    filter_ = {"source_root": sink.namespace, "catalog_key": key}
    catalog.put(key, "Báo cáo doanh thu tháng một".encode())
    catalog.put("other/report.txt", "Truyện cổ tích".encode())
    assert worker.drain() == 2
    assert rag.vector_store.count() == 2
    first = rag.retrieve("doanh thu", k=5, filter=filter_)
    assert len(first) == 1 and first[0].metadata["catalog_revision"] == 1
    catalog.put(key, "Báo cáo lợi nhuận tháng hai".encode())
    with monkeypatch.context() as patch:
        def crash(_):
            raise RuntimeError("injected after durable commit")
        patch.setattr(catalog, "acknowledge_index_event", crash)
        with pytest.raises(RuntimeError, match="injected"):
            worker.drain()
    assert catalog.pending_index_count() == 1
    assert worker.drain() == 1
    docs = rag.retrieve("lợi nhuận", k=5, filter=filter_)
    assert len(docs) == 1 and docs[0].metadata["catalog_revision"] == 2
    assert "tháng hai" in docs[0].page_content
    assert rag.vector_store.count() == 2
    assert sink.reconcile() == {"queued": 0, "orphan_keys": []}
    assert rag.delete_documents(filter_) == 1
    assert sink.reconcile()["queued"] == 1
    assert worker.drain() == 1
    assert rag.vector_store.count() == 2
    assert catalog.archive(key)
    assert worker.drain() == 1
    assert rag.retrieve("doanh thu", k=5, filter=filter_) == []
    assert rag.vector_store.count() == 1
    assert sink.reconcile()["queued"] == 0


def test_rollback_keeps_pending_event(indexed_catalog, monkeypatch):
    catalog, sink, rag = indexed_catalog
    worker = IndexOutboxWorker(catalog, sink)
    key = "a.md"
    catalog.put(key, b"old version")
    worker.drain()
    catalog.put(key, b"new version")
    delete = rag.vector_store.delete
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            delete(*args, **kwargs)
            raise RuntimeError("injected after delete")
        patch.setattr(rag.vector_store, "delete", fail)
        with pytest.raises(RuntimeError, match="injected"):
            worker.drain()
    assert catalog.pending_index_count() == 1
    assert not rag.index_recovery_required
    filter_ = {"source_root": sink.namespace, "catalog_key": key}
    docs = rag.retrieve("old version", filter=filter_)
    assert len(docs) == 1 and docs[0].page_content == "old version"
    assert rag.vector_store.count() == 1
    assert worker.drain() == 1
    docs = rag.retrieve("new version", filter=filter_)
    assert len(docs) == 1 and docs[0].page_content == "new version"
    assert rag.vector_store.count() == 1


def test_unsupported_and_target_binding(indexed_catalog):
    catalog, sink, rag = indexed_catalog
    catalog.put("bad.bin", b"not text")
    with pytest.raises(ValueError, match="Unsupported catalog document format"):
        IndexOutboxWorker(catalog, sink).drain()
    assert catalog.pending_index_count() == 1
    assert rag.vector_store.count() == 0
    with pytest.raises(ValueError, match="different index target"):
        catalog.bind_index_target("another-target")
    assert KnowledgeCatalog(catalog.root).catalog_id == catalog.catalog_id


def test_multiformat_ingestion_and_replay(indexed_catalog):
    from src.core.knowledge_ingestion import ingest_document

    catalog, sink, rag = indexed_catalog
    worker = IndexOutboxWorker(catalog, sink)
    key = "reports/finance.csv"
    first = ingest_document(catalog, key, "chỉ tiêu,giá trị\ndoanh thu,100\nlợi nhuận,20".encode())
    assert first["category"] == "báo_cáo_tài_chính"
    assert worker.drain() == 1
    assert rag.vector_store.count() == 2
    assert ingest_document(catalog, key, catalog.read(key)) == first
    assert worker.drain() == 0
    second = ingest_document(catalog, key, "chỉ tiêu,giá trị\ndoanh thu,200".encode())
    assert second["revision"] == 2
    assert worker.drain() == 1
    docs = rag.retrieve("doanh thu", filter={"source_root": sink.namespace, "catalog_key": key})
    assert len(docs) == 1 and docs[0].metadata["row_number"] == 1
    assert docs[0].metadata["catalog_revision"] == 2
    assert "200" in docs[0].page_content
    assert rag.vector_store.count() == 1
    assert sink.reconcile()["queued"] == 0


def test_partial_chunk_loss_reconciliation(indexed_catalog):
    catalog, sink, rag = indexed_catalog
    worker = IndexOutboxWorker(catalog, sink)
    key = "report.csv"
    catalog.put(key, b"name,value\na,1\nb,2")
    assert worker.drain() == 1
    assert rag.vector_store.count() == 2
    assert sink.reconcile()["queued"] == 0
    # Simulate committed loss in both memory and vector index, same revision.
    assert rag.delete_documents({"source_root": sink.namespace, "row_number": 1}) == 1
    assert rag.vector_store.count() == 1
    assert sink.reconcile()["queued"] == 1
    assert worker.drain() == 1
    assert rag.vector_store.count() == 2
    assert sink.reconcile()["queued"] == 0


def test_restore_and_rebuild_lost_vector_index(monkeypatch, tmp_path):
    from src.core.knowledge_recovery import backup_catalog, restore_catalog

    url = os.getenv("QDRANT_TEST_URL")
    if not url:
        if os.getenv("RAG_REQUIRE_LIBRARY_QDRANT") == "1":
            pytest.fail("Qdrant acceptance service is required")
        pytest.skip("requires isolated Qdrant service")
    monkeypatch.setenv("RAG_BM25_ENGINE", "compact_prefix")
    wrapper = DocumentCachedEmbeddings(HashEmbeddings(dim=64))
    manager = SimpleNamespace(embeddings=wrapper, embed_documents=wrapper.embed_documents,
                              embed_query=wrapper.embed_query)
    monkeypatch.setattr("src.rag.advanced_rag.EmbeddingsManager", lambda **_: manager)
    name = "knowledge_restore_" + uuid.uuid4().hex

    def open_rag():
        return AdvancedRAG(vector_store_provider="qdrant", collection_name=name, vector_store_url=url,
                           transaction_journal_path=str(tmp_path / "undo.sqlite3"),
                           use_hybrid=True, use_reranking=False, use_document_cards=False,
                           use_graph=False, use_parent_context=False, use_cache=False)

    catalog = KnowledgeCatalog(tmp_path / "catalog")
    rag = open_rag()
    try:
        sink = AdvancedRAGCatalogSink(catalog, rag)
        catalog.put("a.txt", b"committed alpha")
        catalog.put("archived.txt", b"archive me")
        IndexOutboxWorker(catalog, sink).drain()
        catalog.archive("archived.txt")
        catalog.put("pending.txt", b"pending beta")
        backup_catalog(catalog, tmp_path / "snapshot.sqlite3")
        # Model total collection loss on the isolated server, after writes stop.
        rag.vector_store.store.client.delete_collection(name)
    finally:
        rag.close_transaction_journal()
        rag.vector_store.close()
    restored = restore_catalog(tmp_path / "snapshot.sqlite3", tmp_path / "restored")
    rag = open_rag()
    try:
        sink = AdvancedRAGCatalogSink(restored, rag)
        assert sink.reconcile()["queued"] == 1
        assert restored.pending_index_count() == 3
        assert IndexOutboxWorker(restored, sink).drain() == 3
        assert rag.vector_store.count() == 2
        for key, query in (("a.txt", "alpha"), ("pending.txt", "beta")):
            docs = rag.retrieve(query, filter={"source_root": sink.namespace, "catalog_key": key})
            assert len(docs) == 1 and query in docs[0].page_content
        assert rag.retrieve("archive", filter={"source_root": sink.namespace,
                                              "catalog_key": "archived.txt"}) == []
        assert sink.reconcile() == {"queued": 0, "orphan_keys": []}
    finally:
        try:
            rag.vector_store.store.client.delete_collection(name)
        finally:
            rag.close_transaction_journal()
            rag.vector_store.close()


def test_batch_mixed_update_archive_and_ack_replay(indexed_catalog, monkeypatch):
    catalog, sink, rag = indexed_catalog
    worker = IndexOutboxWorker(catalog, sink)
    for key in ("a.txt", "b.txt", "c.txt"):
        catalog.put(key, b"old")
    assert worker.drain_batch(batch_size=3) == 3
    assert rag.vector_store.count() == 3
    catalog.put("a.txt", b"new alpha")
    catalog.archive("b.txt")
    catalog.put("d.txt", b"new delta")
    with monkeypatch.context() as patch:
        def fail(*args):
            raise RuntimeError("injected before batch ACK")
        patch.setattr(catalog, "complete_index_batch", fail)
        with pytest.raises(RuntimeError, match="injected"):
            worker.drain_batch(batch_size=3)
    assert catalog.pending_index_count() == 3
    assert worker.drain_batch(batch_size=3) == 3
    assert rag.vector_store.count() == 3
    assert catalog.pending_index_count() == 0
    assert sink.reconcile() == {"queued": 0, "orphan_keys": []}
    assert not rag.retrieve("old", filter={"source_root": sink.namespace, "catalog_key": "b.txt"})


def test_batch_rollback_and_concurrent_supersession(indexed_catalog, monkeypatch):
    catalog, sink, rag = indexed_catalog
    worker = IndexOutboxWorker(catalog, sink)
    catalog.put("a.txt", b"old alpha")
    catalog.put("b.txt", b"old beta")
    worker.drain_batch()
    catalog.put("a.txt", b"new alpha")
    catalog.put("b.txt", b"new beta")
    original = rag.vector_store.delete
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected batch delete failure")
        patch.setattr(rag.vector_store, "delete", fail)
        with pytest.raises(RuntimeError, match="injected"):
            worker.drain_batch()
    assert catalog.pending_index_count() == 2
    assert rag.vector_store.count() == 2
    assert all(d.metadata["catalog_revision"] == 1 for d in rag.vector_store.get_all_documents())
    assert not rag.index_recovery_required
    apply = sink.apply_batch
    with monkeypatch.context() as patch:
        def supersede(payloads):
            receipts = apply(payloads)
            catalog.put("a.txt", b"latest alpha")
            return receipts
        patch.setattr(sink, "apply_batch", supersede)
        assert worker.drain_batch(limit=2) == 2
    assert catalog.pending_index_count() == 1
    assert worker.drain_batch() == 1
    assert rag.vector_store.count() == 2
    assert sink.reconcile()["queued"] == 0
    docs = rag.retrieve("latest", filter={"source_root": sink.namespace, "catalog_key": "a.txt"})
    assert len(docs) == 1 and docs[0].metadata["catalog_revision"] == 3


def test_batch_parse_failure_is_atomic(indexed_catalog):
    catalog, sink, rag = indexed_catalog
    catalog.put("a.txt", b"valid")
    catalog.put("bad.bin", b"invalid")
    with pytest.raises(ValueError, match="Unsupported"):
        IndexOutboxWorker(catalog, sink).drain_batch()
    assert catalog.pending_index_count() == 2
    assert rag.vector_store.count() == 0
