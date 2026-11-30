"""Parity against rank_bm25, including ties, negative IDF, updates and filters."""
import numpy as np
import pytest
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.core.sparse_bm25 import PostingsBM25, tokenize_corpus
from src.core.retriever import RetrieverManager
from src.core.vector_store import VectorStoreManager
from tests.fakes import fake_embeddings_manager


@pytest.mark.parametrize("query", [
    ["common"], ["rare"], ["missing"], ["common", "common", "rare"], [], ["rare", "missing"]
])
def test_score_and_order_parity(query):
    corpus = [["common", "common", "rare"], ["common"], [], ["common", "other"],
              ["common", "other"], ["common"]]
    expected = BM25Okapi(corpus).get_scores(query)
    actual = PostingsBM25(corpus).get_scores(query)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.argsort(actual), np.argsort(expected))


def test_incremental_token_reuse_prunes_deleted_and_rebuilds_idf():
    docs = [Document(page_content=text) for text in ("a b", "b c", "a b", "removed")]
    primary, _, old, stats = tokenize_corpus(docs, str.split, str.split)
    assert stats == {"hits": 1, "misses": 3}
    updated = [Document(page_content=text) for text in ("a b", "new b", "b c")]
    calls = []
    def tokenize(text):
        calls.append(text)
        return text.split()
    current, _, cache, stats = tokenize_corpus(updated, tokenize, str.split, old)
    assert calls == ["new b"]
    assert stats == {"hits": 2, "misses": 1}
    assert "removed" not in cache and "removed" in old
    assert len(primary) == 4
    np.testing.assert_array_equal(PostingsBM25(current).get_scores(["a", "b"]),
                                  BM25Okapi([d.page_content.split() for d in updated]).get_scores(["a", "b"]))


def test_hybrid_parity_with_filters_and_vietnamese(monkeypatch):
    docs = [Document(page_content=text, metadata={"source": str(i), "group": i % 2})
            for i, text in enumerate(["Thạch Sanh đánh chằn tinh", "Tấm Cám và cá bống",
                                      "Sơn Tinh Thủy Tinh", "Thạch Sanh dùng búa"])]
    store = VectorStoreManager("faiss", fake_embeddings_manager())
    store.add_documents(docs, ids=[str(i) for i in range(len(docs))])
    monkeypatch.setenv("RAG_BM25_ENGINE", "legacy")
    a = RetrieverManager(store, documents=docs, use_hybrid=True)
    monkeypatch.setenv("RAG_BM25_ENGINE", "postings")
    b = RetrieverManager(store, documents=docs, use_hybrid=True)
    for query in ("Thạch Sanh", "thach sanh", "unknown"):
        for filter in (None, {"group": 1}):
            assert a.hybrid_search(query, k=2, filter=filter) == b.hybrid_search(query, k=2, filter=filter)
    edited = docs[1:] + [Document(page_content="Bản mới", metadata={"source": "new"})]
    c = RetrieverManager(store, documents=edited, use_hybrid=True,
                         previous_token_cache=b._bm25_token_cache)
    assert c._bm25_token_stats == {"hits": 3, "misses": 1}
    assert docs[0].page_content not in c._bm25_token_cache


def test_tokenless_index_falls_back_to_vector(monkeypatch):
    monkeypatch.setenv("RAG_BM25_ENGINE", "postings")
    monkeypatch.setattr(RetrieverManager, "_tokenize_for_bm25", lambda self, text: [])
    r = RetrieverManager(None, documents=[Document(page_content="")], use_hybrid=True)
    assert r._bm25 is None and r._bm25_folded is None
