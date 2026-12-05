"""Cache correctness, isolation, limits, failures and real vector-store use."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.core.embeddings import DocumentCachedEmbeddings, EmbeddingsManager
from src.core.vector_store import VectorStoreManager
from tests.fakes import HashEmbeddings


def test_order_duplicates_copies_and_query_separation():
    inner = HashEmbeddings(dim=16)
    cache = DocumentCachedEmbeddings(inner)
    a = cache.embed_documents(["alpha", "beta", "alpha"])
    assert a[0] == a[2] and a[0] is not a[2]
    assert inner.documents_embedded == 2
    a[0][0] = 100
    assert cache.embed_documents(["alpha", "beta"]) == [a[2], a[1]]
    assert inner.documents_embedded == 2
    assert cache.embed_query("alpha") == a[2]
    stats = cache.document_cache_stats()
    assert (stats["requests"], stats["hits"], stats["misses"], stats["batch_duplicates"]) == (5, 2, 2, 1)


def test_lru_byte_budget_and_clear():
    inner = HashEmbeddings(dim=16)
    cache = DocumentCachedEmbeddings(inner, max_entries=2, max_bytes=4096)
    cache.embed_documents(["a", "b"])
    cache.embed_documents(["a"])
    cache.embed_documents(["c"])
    assert cache.document_cache_stats()["evictions"] == 1
    cache.embed_documents(["b"])
    assert inner.documents_embedded == 4
    cache.clear_document_cache()
    assert cache.document_cache_stats()["entries"] == 0
    assert cache.document_cache_stats()["accounted_bytes"] == 0
    tiny = DocumentCachedEmbeddings(inner, max_entries=4, max_bytes=1)
    tiny.embed_documents(["a", "a"])
    assert tiny.document_cache_stats()["entries"] == 0


def test_concurrent_misses_coalesce_and_instances_are_isolated():
    inner = HashEmbeddings(dim=16)
    cache = DocumentCachedEmbeddings(inner)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(cache.embed_documents, [["same"]] * 16))
    assert all(row == results[0] for row in results)
    assert inner.documents_embedded == 1
    other = DocumentCachedEmbeddings(HashEmbeddings(dim=32))
    assert len(other.embed_documents(["same"])[0]) == 32


@pytest.mark.parametrize("bad", [[], [[float("nan")], [1]], [[1], [1, 2]]])
def test_bad_provider_batch_is_not_cached(bad):
    class Bad(HashEmbeddings):
        def embed_documents(self, texts):
            return bad
    cache = DocumentCachedEmbeddings(Bad())
    with pytest.raises(ValueError):
        cache.embed_documents(["a", "b"])
    assert cache.document_cache_stats()["entries"] == 0


def test_opt_in_and_local_model_only(monkeypatch):
    monkeypatch.setenv("RAG_DOCUMENT_EMBEDDING_CACHE", "on")
    manager = EmbeddingsManager(provider="huggingface")
    monkeypatch.setattr(manager, "_create_embeddings", lambda: HashEmbeddings())
    assert isinstance(manager.embeddings, DocumentCachedEmbeddings)
    with pytest.raises(ValueError, match="local models"):
        EmbeddingsManager(provider="openai")


def test_faiss_replacement_and_metadata_not_cached():
    inner = HashEmbeddings(dim=32)
    cache = DocumentCachedEmbeddings(inner)
    manager = SimpleNamespace(embeddings=cache, embed_documents=cache.embed_documents,
                              embed_query=cache.embed_query)
    store = VectorStoreManager("faiss", manager)
    store.add_documents([Document(page_content="alpha", metadata={"version": 1})], ids=["a"])
    store.add_documents([Document(page_content="alpha", metadata={"version": 2})], ids=["a"])
    assert inner.documents_embedded == 1
    assert store.similarity_search("alpha", k=1)[0].metadata["version"] == 2
    store.add_documents([Document(page_content="beta", metadata={"version": 3})], ids=["a"])
    assert inner.documents_embedded == 2
    assert store.similarity_search("beta", k=1)[0].page_content == "beta"
