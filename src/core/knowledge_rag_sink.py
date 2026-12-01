"""Opt-in bridge from a durable knowledge catalog to journaled AdvancedRAG."""
from collections import defaultdict
from hashlib import sha256
from pathlib import PurePosixPath

from langchain_core.documents import Document

from src.core.index_outbox import consumer_lock


class AdvancedRAGCatalogSink:
    """Single-owner, text-only bridge; stable identity and atomic replacement.

    All writes to the reserved catalog namespace must go through this worker.
    The target must have an active Qdrant journal and hybrid retrieval.
    Cards, graph, contextual chunking and metadata enhancement are not supported
    by this first deterministic adapter. This is eventual consistency.
    """

    def __init__(self, catalog, rag):
        if (rag._journal is None or rag.vector_store.config.provider != "qdrant"
                or not rag.use_hybrid or rag._card_store is not None or rag._graph is not None
                or rag._contextual_chunker is not None or rag._metadata_enhancer is not None):
            raise ValueError("Requires journaled Qdrant hybrid index without optional derivatives")
        rag._assert_index_available()
        catalog.bind_index_target(rag._journal.identity)
        self.catalog = catalog
        self.rag = rag
        self.namespace = "knowledge-v2:" + catalog.catalog_id

    def _identity(self, key):
        # Stable chunk IDs use relative_source, so include the namespace here.
        name = sha256((self.namespace + "\0" + key).encode("utf-8")).hexdigest()
        return {"source_root": self.namespace, "relative_source": name}

    def replace(self, event, content):
        key = event["logical_key"]
        if PurePosixPath(key).suffix.lower() not in (".txt", ".text", ".md", ".markdown"):
            raise ValueError("Only UTF-8 text/Markdown is supported by this adapter")
        if sha256(content).hexdigest() != event["sha256"]:
            raise ValueError("Content digest mismatch")
        text = content.decode("utf-8-sig")
        if not text.strip():
            raise ValueError("Empty documents cannot be indexed")
        identity = self._identity(key)
        metadata = {
            **identity,
            "source": self.namespace + "/" + identity["relative_source"],
            "file_name": PurePosixPath(key).name,
            "source_sha256": event["sha256"],
            "catalog_key": key,
            "catalog_revision": event["revision"],
            "catalog_sha256": event["sha256"],
            "catalog_category": event["category"],
        }
        # Use the existing transactional replacement API without temporary-file
        # timestamps or user metadata overriding reserved identity fields.
        self.rag._index_prepared([Document(page_content=text, metadata=metadata)],
                                 replaced=[identity])

    def remove(self, event):
        self.rag.delete_documents(self._identity(event["logical_key"]))

    def _snapshot(self, docs):
        state = defaultdict(set)
        points = {}
        for doc in docs:
            meta = doc.metadata
            if meta.get("source_root") != self.namespace:
                continue
            key = meta.get("catalog_key")
            chunk_id = meta.get("chunk_id")
            if (not isinstance(key, str) or not chunk_id or chunk_id in points
                    or meta.get("relative_source") != self._identity(key)["relative_source"]):
                raise RuntimeError("Invalid catalog namespace index metadata")
            state[key].add((meta.get("catalog_revision"), meta.get("catalog_sha256")))
            points[chunk_id] = (doc.page_content, key, meta.get("catalog_revision"),
                                meta.get("catalog_sha256"))
        return dict(state), points

    def reconcile(self):
        """Detect catalog drift; enqueue missing/stale revisions, never delete orphans.

        A memory/vector divergence is fail-closed; restore/restart the owning
        index before attempting repair. This is a full scan, not a hot-path call.
        """
        with consumer_lock(self.catalog.root / ".index-consumer.lock"):
            with self.rag._index_lock.read():
                self.rag._assert_index_available()
                state, memory = self._snapshot(self.rag._chunks)
                _, persisted = self._snapshot(self.rag.vector_store.get_all_documents())
                if memory != persisted:
                    raise RuntimeError("Catalog index memory/vector divergence; recover index first")
            return self.catalog.reconcile_index_state(state)
