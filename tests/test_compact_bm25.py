"""Exact scores, ordering, update/deletion and immutable-generation regression."""
import random

import numpy as np
import pytest
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.core.compact_bm25 import CompactBM25, frequency_corpus
from src.core.retriever import RetrieverManager
from src.core.vector_store import VectorStoreManager
from tests.fakes import fake_embeddings_manager


@pytest.mark.parametrize("seed", range(4))
def test_reference_parity(seed):
    rng = random.Random(seed)
    corpus = [["common", *[rng.choice(["a", "b", "c", "rare"]) for _ in range(i % 9)]]
              for i in range(80)] + [[], ["unique"], ["unique"]]
    legacy, compact = BM25Okapi(corpus), CompactBM25(corpus)
    for query in ([], ["common"], ["a", "a", "b"], ["unique"], ["missing"], ["rare", "common"]):
        a, b = legacy.get_scores(query), compact.get_scores(query)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.argsort(a), np.argsort(b))
    assert compact.posting_buffer_bytes == 8 * sum(len(set(doc)) for doc in corpus)
    assert not hasattr(compact, "doc_freqs")


def test_refresh_reuses_counts_without_mutating_previous_generation():
    docs = [Document(page_content=t) for t in ("a b b", "b c", "removed", "a b b")]
    rows, _, cache, stats = frequency_corpus(docs, str.split, str.split)
    old = CompactBM25.from_frequencies(rows)
    original = old.get_scores(["b", "removed"])
    edited = [docs[1], docs[0], Document(page_content="new b"), docs[0]]
    calls = []
    def tokenize(text):
        calls.append(text)
        return text.split()
    rows, _, new_cache, stats = frequency_corpus(edited, tokenize, str.split, cache)
    assert calls == ["new b"] and stats == {"hits": 3, "misses": 1}
    assert "removed" not in new_cache and "removed" in cache
    assert new_cache["a b b"] is cache["a b b"]
    new = CompactBM25.from_frequencies(rows)
    expected = BM25Okapi([doc.page_content.split() for doc in edited])
    np.testing.assert_array_equal(new.get_scores(["b", "new", "removed"]),
                                  expected.get_scores(["b", "new", "removed"]))
    np.testing.assert_array_equal(old.get_scores(["b", "removed"]), original)


def test_empty_corpus_and_tokens():
    assert CompactBM25([]).get_scores(["x"]).size == 0
    np.testing.assert_array_equal(CompactBM25([[], []]).get_scores(["x"]), [0, 0])


def test_hybrid_compact_matches_legacy_with_vietnamese_filters(monkeypatch):
    docs = [Document(page_content=text, metadata={"source": str(i), "group": i % 2})
            for i, text in enumerate(["Thạch Sanh đánh chằn tinh", "Tấm Cám và cá bống",
                                      "Sơn Tinh Thủy Tinh", "Thạch Sanh dùng búa"])]
    store = VectorStoreManager("faiss", fake_embeddings_manager())
    store.add_documents(docs, ids=[str(i) for i in range(len(docs))])
    monkeypatch.setenv("RAG_BM25_ENGINE", "legacy")
    a = RetrieverManager(store, documents=docs, use_hybrid=True)
    monkeypatch.setenv("RAG_BM25_ENGINE", "compact")
    b = RetrieverManager(store, documents=docs, use_hybrid=True)
    for query in ("Thạch Sanh", "thach sanh", "unknown"):
        for filter in (None, {"group": 1}):
            assert a.hybrid_search(query, k=2, filter=filter) == b.hybrid_search(query, k=2, filter=filter)
    changed = docs[1:] + [Document(page_content="Bản mới", metadata={"source": "new"})]
    c = RetrieverManager(store, documents=changed, use_hybrid=True,
                         previous_frequency_cache=b._bm25_frequency_cache)
    assert c._bm25_frequency_stats == {"hits": 3, "misses": 1}
    assert docs[0].page_content not in c._bm25_frequency_cache
