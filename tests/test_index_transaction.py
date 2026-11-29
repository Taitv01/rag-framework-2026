"""Fault injection across Qdrant chunks, cards, graph and manifest."""
import os
import subprocess
import sys
import uuid

import pytest

from src.core.index_transaction import IndexRecoveryRequired
from tests.test_graph_index import make_rag, write_corpus


def snapshot(rag):
    stores = [rag.vector_store, rag._card_store, rag._graph.entity_store, rag._graph.report_store]
    result = {}
    for store in stores:
        points, offset = store.store.client.scroll(store.config.collection_name, limit=1000,
                                                   with_payload=True, with_vectors=True)
        assert offset is None
        result[store.config.collection_name] = sorted(
            [(str(p.id), p.payload, p.vector) for p in points], key=lambda p: p[0])
    return result


def assert_snapshot(actual, expected):
    """Exact point IDs and payloads; Qdrant cosine normalization is float32."""
    assert actual.keys() == expected.keys()
    for name in expected:
        assert len(actual[name]) == len(expected[name])
        for (aid, apayload, avec), (eid, epayload, evec) in zip(actual[name], expected[name]):
            assert aid == eid
            assert apayload == epayload
            assert avec == pytest.approx(evec, rel=1e-6, abs=1e-7)


def build(monkeypatch, tmp_path):
    return make_rag(monkeypatch, tmp_path, provider="qdrant", use_document_cards=True,
                    transaction_journal_path=str(tmp_path / "undo.sqlite3"))[0]


@pytest.mark.parametrize("failure", ["card", "entity", "report", "manifest"])
def test_cross_store_rollback(monkeypatch, tmp_path, failure):
    rag = build(monkeypatch, tmp_path)
    corpus = write_corpus(tmp_path / "docs")
    manifest = tmp_path / "manifest.json"
    rag.refresh_markdown_directory(corpus, manifest_path=manifest)
    original = snapshot(rag)
    manifest_before = manifest.read_bytes()
    count = rag.num_chunks
    # Delete a whole document; this exercises chunk/card/entity/report mutations.
    (corpus / "thach_sanh.md").unlink()
    if failure == "manifest":
        from src.core.markdown_index import MarkdownFolderIndexer
        owner, method = MarkdownFolderIndexer, "save_manifest"
    else:
        owner, method = {
            "card": (rag._card_store, "delete"),
            "entity": (rag._graph.entity_store, "delete"),
            "report": (rag._graph.report_store, "delete"),
        }[failure]
    real = getattr(owner, method)

    def broken(*args, **kwargs):
        real(*args, **kwargs)
        raise RuntimeError("injected after durable write")

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, broken)
        with pytest.raises(RuntimeError, match="injected"):
            rag.refresh_markdown_directory(corpus, manifest_path=manifest)
    assert_snapshot(snapshot(rag), original)
    assert manifest.read_bytes() == manifest_before
    assert rag.num_chunks == count
    assert not rag.index_recovery_required
    rag.close_transaction_journal()
    rag.vector_store.close()


def test_crash_recovery_and_lease(monkeypatch, tmp_path):
    rag = build(monkeypatch, tmp_path)
    corpus = write_corpus(tmp_path / "docs")
    rag.add_documents(corpus)
    original = snapshot(rag)
    with pytest.raises((OSError, RuntimeError)):
        build(monkeypatch, tmp_path)
    rag.close_transaction_journal()
    rag.vector_store.close()
    code = """
import sys, os
from pathlib import Path
from unittest.mock import patch
from tests.fakes import fake_embeddings_manager
from src.rag.advanced_rag import AdvancedRAG
from langchain_core.documents import Document
p = Path(sys.argv[1])
with patch("src.rag.advanced_rag.EmbeddingsManager", lambda **_: fake_embeddings_manager()):
    rag = AdvancedRAG(vector_store_provider="qdrant", persist_directory=str(p / "store_qdrant"),
                      use_graph=True, use_document_cards=True, use_reranking=False,
                      transaction_journal_path=str(p / "undo.sqlite3"))
    rag._journal.begin()
    rag.vector_store.delete(filter={"file_name": "thach_sanh.md"})
    rag._card_store.add_documents([Document(page_content="uncommitted")], ids=["new-card"])
    rag._graph.entity_store.delete(filter={"file_name": "thach_sanh.md"})
    rag._graph.report_store.add_documents([Document(page_content="uncommitted")], ids=["new-report"])
    os._exit(73)
"""
    process = subprocess.run([sys.executable, "-c", code, str(tmp_path)],
                             env={**os.environ, "RAG_DISABLE_DOTENV": "1"}, timeout=60)
    assert process.returncode == 73
    reopened = build(monkeypatch, tmp_path)
    assert_snapshot(snapshot(reopened), original)
    assert not reopened.index_recovery_required
    reopened.close_transaction_journal()
    reopened.vector_store.close()


def test_failed_rollback_blocks_until_restart(monkeypatch, tmp_path):
    rag = build(monkeypatch, tmp_path)
    rag.add_documents(write_corpus(tmp_path / "docs"))
    original = snapshot(rag)
    real = rag._card_store.delete

    def fail(*args, **kwargs):
        real(*args, **kwargs)
        raise RuntimeError("write failure")

    def offline(_):
        raise OSError("storage unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(rag._card_store, "delete", fail)
        patch.setattr(rag._journal, "_undo", offline)
        with pytest.raises(IndexRecoveryRequired):
            rag.delete_documents({"file_name": "thach_sanh.md"})
    assert rag.index_recovery_required
    with pytest.raises(IndexRecoveryRequired):
        rag.retrieve("Thạch Sanh")
    with pytest.raises(IndexRecoveryRequired):
        rag.list_documents()
    rag.close_transaction_journal()
    rag.vector_store.close()
    recovered = build(monkeypatch, tmp_path)
    assert_snapshot(snapshot(recovered), original)
    recovered.close_transaction_journal()
    recovered.vector_store.close()


def test_committed_state_survives_restart(monkeypatch, tmp_path):
    rag = build(monkeypatch, tmp_path)
    rag.add_documents(write_corpus(tmp_path / "docs"))
    rag.delete_documents({"file_name": "thach_sanh.md"})
    after = snapshot(rag)
    rag.close_transaction_journal()
    rag.vector_store.close()
    reopened = build(monkeypatch, tmp_path)
    assert_snapshot(snapshot(reopened), after)
    assert not any(d["file_name"] == "thach_sanh.md" for d in reopened.list_documents())
    reopened.close_transaction_journal()
    reopened.vector_store.close()



@pytest.mark.skipif(not os.getenv("QDRANT_TEST_URL"), reason="requires CI Qdrant service")
def test_server_rollback_after_graph_write(monkeypatch, tmp_path):
    name = "transaction_" + uuid.uuid4().hex
    rag, _ = make_rag(monkeypatch, tmp_path, provider="qdrant", use_document_cards=True,
                      collection_name=name, vector_store_url=os.environ["QDRANT_TEST_URL"],
                      transaction_journal_path=str(tmp_path / "server.sqlite3"))
    try:
        rag.add_documents(write_corpus(tmp_path / "docs"))
        original = snapshot(rag)
        real = rag._graph.report_store.delete

        def broken(*args, **kwargs):
            real(*args, **kwargs)
            # Rollback must not call the embedding model.
            def unavailable(*args, **kwargs):
                raise AssertionError("embedding called during undo")
            monkeypatch.setattr(rag.embeddings.embeddings, "embed_documents", unavailable)
            raise RuntimeError("server write fault")

        with monkeypatch.context() as patch:
            patch.setattr(rag._graph.report_store, "delete", broken)
            with pytest.raises(RuntimeError, match="server write fault"):
                rag.delete_documents({"file_name": "thach_sanh.md"})
        assert_snapshot(snapshot(rag), original)
        assert not rag.index_recovery_required
    finally:
        client = rag.vector_store.store.client
        for store in rag._journal.stores.values():
            client.delete_collection(store.config.collection_name)
        rag.close_transaction_journal()
        rag.vector_store.close()


def test_api_blocks_failed_index(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from src.api.app import create_app

    rag = build(monkeypatch, tmp_path)
    app = create_app(rag_type="naive", vector_store_provider="faiss")
    app.state.rag = rag
    rag._index_failed = True
    client = TestClient(app)
    try:
        assert client.get("/ready").status_code == 503
        assert client.get("/documents").status_code == 503
        assert client.post("/query", json={"question": "test"}).status_code == 503
    finally:
        rag.close_transaction_journal()
        rag.vector_store.close()
