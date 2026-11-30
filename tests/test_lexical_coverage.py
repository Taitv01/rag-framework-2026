"""Lexical safeguard: no filter bypass, ties, or explicit-weight override."""
import numpy as np
import pytest
from langchain_core.documents import Document

from src.core.lexical_coverage import protected_lexical_document
from src.core.retriever import RetrieverManager
from src.core.vector_store import VectorStoreManager
from tests.fakes import fake_embeddings_manager


@pytest.mark.parametrize("scores,k,expected", [
    ([10, 1], 5, True), ([10, 9], 5, False), ([10, 10], 5, False),
    ([0, 0], 5, False), ([-1, -2], 5, False), ([float("nan"), 1], 5, False),
    ([10, 1], 1, False), ([1], 2, True), ([], 5, False),
])
def test_strong_positive_unique_leader(scores, k, expected):
    rows = [(str(i), score) for i, score in enumerate(scores)]
    assert (protected_lexical_document(rows, k) is not None) == expected


@pytest.mark.parametrize("engine", ["legacy", "postings", "compact"])
def test_dense_collision_does_not_discard_strong_lexical_hit(monkeypatch, engine):
    docs = [Document(page_content=f"tài liệu {i}", metadata={"source": str(i), "group": "a"})
            for i in range(8)]
    docs.append(Document(page_content="outside", metadata={"source": "outside", "group": "b"}))
    store = VectorStoreManager("faiss", fake_embeddings_manager())
    store.add_documents(docs, ids=[str(i) for i in range(len(docs))])
    # Equal dense distances model a collision: all normalize to 1.
    def dense(query, k, filter=None):
        assert filter == {"group": "a"}
        return [(doc, 0.1) for doc in docs[1:8]][:k]
    monkeypatch.setattr(store, "similarity_search_with_score", dense)
    monkeypatch.setenv("RAG_BM25_ENGINE", engine)
    monkeypatch.setenv("RAG_ADAPTIVE_HYBRID", "off")
    monkeypatch.setenv("RAG_LEXICAL_COVERAGE", "off")
    a = RetrieverManager(store, documents=docs, use_hybrid=True)
    monkeypatch.setenv("RAG_LEXICAL_COVERAGE", "on")
    b = RetrieverManager(store, documents=docs, use_hybrid=True)
    # A stronger lexical hit outside the filter must not be selected.
    for retriever in (a, b):
        monkeypatch.setattr(retriever, "_bm25_scores",
                            lambda query: np.array([10.0] + [1.0]*7 + [100.0]))
    filt = {"group": "a"}
    old = a.hybrid_search("mã hồ sơ", k=5, filter=filt)
    new = b.hybrid_search("mã hồ sơ", k=5, filter=filt)
    assert docs[0] not in old
    assert new[:4] == old[:4] and new[-1] == docs[0]
    assert len(new) == 5 and len({d.metadata["source"] for d in new}) == 5
    assert all(d.metadata["group"] == "a" for d in new)
    assert a.hybrid_search("mã hồ sơ", k=5, filter=filt, bm25_weight=0) == (
        b.hybrid_search("mã hồ sơ", k=5, filter=filt, bm25_weight=0))
    assert a.hybrid_search("mã hồ sơ", k=1, filter=filt) == (
        b.hybrid_search("mã hồ sơ", k=1, filter=filt))
