"""Opt-in bridge from a durable knowledge catalog to journaled AdvancedRAG."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import PurePosixPath

from src.core.index_outbox import consumer_lock
from src.core.knowledge_ingestion import extract_catalog_documents


class AdvancedRAGCatalogSink:
    """Single-owner, multi-format bridge; stable identity and atomic replacement.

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

    def _prepare(self, event, content):
        key = event["logical_key"]
        if sha256(content).hexdigest() != event["sha256"]:
            raise ValueError("Content digest mismatch")
        docs = extract_catalog_documents(key, content)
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
        for doc in docs:
            doc.metadata.update(metadata)
        return docs, identity

    def replace(self, event, content):
        key = event["logical_key"]
        docs, identity = self._prepare(event, content)
        # Serialize with other ingestion until the committed generation is measured.
        with self.rag._ingest_lock:
            self.rag._index_prepared(docs, replaced=[identity])
            with self.rag._index_lock.read():
                _, points = self._snapshot(
                    doc for doc in self.rag._chunks if doc.metadata.get("catalog_key") == key)
                count, fingerprint = self._fingerprints(points).get(key, (0, ""))
            self.catalog.record_index_receipt(event, count, fingerprint)

    def apply_batch(self, payloads):
        """One journaled transaction, one retriever refresh, one receipt per key.

        Parse before touching the index. Bound aggregate extracted content; on
        failure the entire batch remains pending and can be retried smaller.
        """
        if not payloads or len(payloads) > 128:
            raise ValueError("Invalid index batch size")
        docs, names, keys, active = [], [], set(), {}
        chars = 0
        for event, content in payloads:
            key = event["logical_key"]
            if key in keys:
                raise ValueError("Duplicate logical key in batch")
            keys.add(key)
            names.append(self._identity(key)["relative_source"])
            if not event["archived"]:
                loaded, _ = self._prepare(event, content)
                chars += sum(len(doc.page_content) for doc in loaded)
                if chars > 8_000_000 or len(docs) + len(loaded) > 40_000:
                    raise ValueError("Batch extraction limit exceeded; retry with smaller batch")
                docs.extend(loaded)
                active[key] = (event["revision"], event["sha256"])
        # A list-valued relative_source matches any listed key, scoped to this
        # namespace. Avoid N corpus scans for N individual replacement filters.
        scope = {"source_root": self.namespace, "relative_source": names}
        with self.rag._ingest_lock:
            self.rag._index_prepared(docs, replaced=[scope])
            with self.rag._index_lock.read():
                state, points = self._snapshot(
                    doc for doc in self.rag._chunks if doc.metadata.get("catalog_key") in keys)
                expected = {key: {value} for key, value in active.items()}
                if state != expected:
                    raise RuntimeError("Committed batch state mismatch; replay required")
                receipts = self._fingerprints(points)
            return receipts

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

    @staticmethod
    def _fingerprints(points):
        groups = defaultdict(list)
        for chunk_id, (text, key, revision, digest) in points.items():
            groups[key].append((chunk_id, sha256(text.encode("utf-8")).hexdigest(), revision, digest))
        return {key: (len(rows), sha256(json.dumps(sorted(rows), separators=(",", ":"),
                                                    ensure_ascii=False).encode("utf-8")).hexdigest())
                for key, rows in groups.items()}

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
            return self.catalog.reconcile_index_state(state, self._fingerprints(memory))
