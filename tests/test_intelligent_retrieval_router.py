"""Bounded fallback, scope invariants and actual shared Qdrant acceptance."""
import pytest
from langchain_core.documents import Document

from src.core.intelligent_retrieval_router import IntelligentRetrievalRouter
from src.core.knowledge_domain_router import CatalogRoute
from src.core.index_outbox import IndexOutboxWorker
from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_rag_sink import AdvancedRAGCatalogSink
from tests.test_knowledge_domain_router import FakeRAG, FINANCE, RESEARCH, PRIVATE
from tests.test_knowledge_rag_sink import indexed_catalog as indexed_catalog


def passage(route, key, content):
    return Document(page_content=content, metadata={"source_root": route.namespace, "catalog_key": key})


@pytest.fixture
def engine():
    rag = FakeRAG()
    return IntelligentRetrievalRouter(rag, [FINANCE, RESEARCH, PRIVATE]), rag


def test_primary_full_preserves_rank(engine):
    router, rag = engine
    rag.docs = [passage(FINANCE, "a.txt", "Doanh thu"), passage(RESEARCH, "a.txt", "Nghiên cứu")]
    result = router.retrieve("Doanh thu", allowed_catalogs=["finance", "research"], k=2)
    assert result.documents == tuple(rag.docs)
    assert result.diagnostics.backend_calls == 1
    assert result.diagnostics.lexical_coverage == 1.0
    assert not result.diagnostics.underfilled
    assert len(rag.calls) == 1


def test_supplement_scope_and_dedup(engine, monkeypatch):
    router, rag = engine
    a = passage(FINANCE, "a.txt", "doanh thu")
    b = passage(FINANCE, "b.txt", "lợi nhuận")
    c = passage(FINANCE, "c.txt", "chi phí")

    def retrieve(query, **kwargs):
        rag.calls.append((query, kwargs))
        return [a] if kwargs["use_hybrid"] else [a, b, b, c]

    monkeypatch.setattr(rag, "retrieve", retrieve)
    result = router.retrieve("So sánh doanh thu và lợi nhuận",
                             allowed_catalogs=["finance", "research"],
                             requested_catalogs=["finance"], k=3)
    assert result.documents == (a, b, c)
    assert result.diagnostics.fallback_count == 2
    assert result.diagnostics.backend_calls == 2
    assert result.diagnostics.unique_sources == 3
    assert rag.calls[0][1]["filter"] == rag.calls[1][1]["filter"] == {"source_root": [FINANCE.namespace]}
    assert rag.calls[1][1]["k"] == 9
    assert rag.calls[1][1]["use_hybrid"] is False


def test_empty_and_bounded_depth(engine):
    router, rag = engine
    result = router.retrieve("So sánh doanh thu", allowed_catalogs=["finance"], k=50)
    assert result.documents == ()
    assert result.diagnostics.underfilled
    assert result.diagnostics.backend_calls == 2
    assert rag.calls[-1][1]["k"] == 50


def test_review_and_denied_never_call(engine):
    router, rag = engine
    result = router.retrieve("Xóa toàn bộ tài liệu", allowed_catalogs=["finance"])
    assert result.diagnostics.backend_calls == 0
    assert result.documents == ()
    with pytest.raises(PermissionError):
        router.retrieve("Doanh thu", allowed_catalogs=["finance"], requested_catalogs=["private"])
    assert not rag.calls


@pytest.mark.parametrize("bad_phase", ["primary", "fallback"])
def test_scope_violation_no_partial_result(engine, monkeypatch, bad_phase):
    router, rag = engine

    def retrieve(query, **kwargs):
        rag.calls.append((query, kwargs))
        bad = kwargs["use_hybrid"] == (bad_phase == "primary")
        return [passage(PRIVATE if bad else FINANCE, "a.txt", "unexpected")]

    monkeypatch.setattr(rag, "retrieve", retrieve)
    with pytest.raises(RuntimeError, match="scope violation"):
        router.retrieve("doanh thu", allowed_catalogs=["finance"])
    assert len(rag.calls) == (1 if bad_phase == "primary" else 2)


def test_backend_error_is_not_fallback(engine, monkeypatch):
    router, rag = engine

    def fail(query, **kwargs):
        rag.calls.append((query, kwargs))
        raise TimeoutError("backend")

    monkeypatch.setattr(rag, "retrieve", fail)
    with pytest.raises(TimeoutError):
        router.retrieve("doanh thu", allowed_catalogs=["finance"])
    assert len(rag.calls) == 1


def test_shared_qdrant_underfill(indexed_catalog, tmp_path):
    public, public_sink, rag = indexed_catalog
    private = KnowledgeCatalog(tmp_path / "private")
    private_sink = AdvancedRAGCatalogSink(private, rag)
    public.put("report.txt", "Doanh thu là 100".encode())
    private.put("report.txt", "Doanh thu bí mật là 999".encode())
    IndexOutboxWorker(public, public_sink).drain_batch()
    IndexOutboxWorker(private, private_sink).drain_batch()
    router = IntelligentRetrievalRouter(rag, [
        CatalogRoute("public", public.catalog_id), CatalogRoute("private", private.catalog_id)])
    result = router.retrieve("Doanh thu", allowed_catalogs=["public"], k=5)
    assert len(result.documents) == 1
    assert result.documents[0].metadata["source_root"] == public_sink.namespace
    assert "100" in result.documents[0].page_content
    assert result.diagnostics.backend_calls == 2
    assert result.diagnostics.fallback_count == 0
    assert result.diagnostics.underfilled
