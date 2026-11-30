"""Adaptive candidate planning preserves caller options and metadata filters."""
import pytest
from langchain_core.documents import Document

from src.core.adaptive_hybrid import plan_hybrid
from src.core.retriever import RetrieverManager
from src.core.vector_store import VectorStoreManager
from tests.fakes import fake_embeddings_manager


@pytest.mark.parametrize("query,route,depth,weight", [
    ("Thạch Sanh", "short", 8, 0.3),
    ("So sánh Sơn Tinh và Thủy Tinh", "broad", 15, 0.3),
    ("so sanh son tinh va thuy tinh", "broad", 15, 0.3),
    ('Tìm "cá bống" trong truyện', "lexical", 10, 0.4),
    ("Mã ABC-123 là gì?", "lexical", 10, 0.4),
    ("Thạch Sanh đánh chằn tinh bằng gì?", "balanced", 10, 0.3),
    ("", "balanced", 10, 0.3),
])
def test_plan(query, route, depth, weight):
    plan = plan_hybrid(query, 5)
    assert (plan.route, plan.candidate_k, plan.bm25_weight) == (route, depth, weight)
    assert plan.bm25_weight + plan.vector_weight == pytest.approx(1.0)
    assert 5 <= plan.candidate_k <= 15


def test_custom_weights_and_invalid_k():
    plan = plan_hybrid("So sánh hai truyện", 5, 0.0, 1.0)
    assert (plan.route, plan.candidate_k, plan.bm25_weight) == ("custom", 10, 0.0)
    with pytest.raises(ValueError):
        plan_hybrid("a", 0)
    with pytest.raises(ValueError):
        plan_hybrid("a", 1, float("nan"), 0.7)


@pytest.mark.parametrize("engine", ["legacy", "postings", "compact"])
def test_integration_candidate_depth_and_filter(monkeypatch, engine):
    docs = [Document(page_content=f"Thạch Sanh tài liệu {i}", metadata={"source": str(i), "group": i % 2})
            for i in range(20)]
    store = VectorStoreManager("faiss", fake_embeddings_manager())
    store.add_documents(docs, ids=[str(i) for i in range(len(docs))])
    original = store.similarity_search_with_score
    calls = []
    def record(query, k, filter=None):
        calls.append((k, filter))
        return original(query, k=k, filter=filter)
    monkeypatch.setattr(store, "similarity_search_with_score", record)
    monkeypatch.setenv("RAG_BM25_ENGINE", engine)
    monkeypatch.setenv("RAG_ADAPTIVE_HYBRID", "on")
    retriever = RetrieverManager(store, documents=docs, use_hybrid=True)
    filt = {"group": 1}
    result = retriever.hybrid_search("Thạch Sanh", k=4, filter=filt)
    assert calls[-1] == (6, filt)
    assert len(result) == 4 and all(d.metadata["group"] == 1 for d in result)
    retriever.hybrid_search("So sánh hai truyện", k=4, filter=filt)
    assert calls[-1] == (12, filt)
    retriever.hybrid_search("Thạch Sanh", k=4, filter=filt, bm25_weight=0)
    assert calls[-1] == (8, filt)
    # No per-request mutation of default weights or filter.
    assert retriever.config.bm25_weight == 0.3
    monkeypatch.setenv("RAG_ADAPTIVE_HYBRID", "off")
    fixed = RetrieverManager(store, documents=docs, use_hybrid=True)
    fixed.hybrid_search("Thạch Sanh", k=4, filter=filt)
    assert calls[-1] == (8, filt)
