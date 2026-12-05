"""Single-writer durable undo journal for Qdrant-backed AdvancedRAG.

The SQLite commit of each undo record precedes the corresponding Qdrant write.
An interrupted transaction is reversed in descending sequence order. Undo
operations restore original point IDs, payloads and vectors without inference.
Only the owning AdvancedRAG process may read/write the managed collections.
"""
import base64
import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path


class IndexRecoveryRequired(RuntimeError):
    """The index is not safe to serve until rollback succeeds."""


def _sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class IndexJournal:
    def __init__(self, path, stores):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.stores = {s.config.collection_name: s for s in stores}
        if not self.stores or any(s.config.provider != "qdrant" for s in stores):
            raise ValueError("Transactional indexing requires Qdrant")
        identity = [
            (name, s.config.url or os.getenv("QDRANT_URL", ""),
             str(Path(s.config.persist_directory).resolve()) if s.config.persist_directory else "")
            for name, s in sorted(self.stores.items())
        ]
        self.identity = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        self.active = False
        self.blocked = False
        # Process-level ownership protects recovery and mutations from a second
        # journal owner. It cannot protect external Qdrant clients.
        self._lease = open(str(self.path) + ".lock", "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self._lease.seek(0)
                if not self._lease.read(1):
                    self._lease.write(b"0")
                    self._lease.flush()
                self._lease.seek(0)
                msvcrt.locking(self._lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
            with self._db() as db:
                db.execute("CREATE TABLE IF NOT EXISTS tx (identity TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS undo (seq INTEGER PRIMARY KEY, data TEXT NOT NULL)")
            _sync_directory(self.path.parent)
            self.recover()
        except BaseException:
            self.close()
            raise
        for store in stores:
            store._journal = self

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    def close(self):
        if self.active:
            raise RuntimeError("Cannot close an active index transaction")
        self._lease.close()

    def begin(self):
        if self.blocked or self.active:
            raise IndexRecoveryRequired("Index transaction unavailable")
        with self._db() as db:
            if db.execute("SELECT COUNT(*) FROM tx").fetchone()[0]:
                self.blocked = True
                raise IndexRecoveryRequired("Unresolved index journal")
            db.execute("INSERT INTO tx VALUES (?)", (self.identity,))
        self.active = True

    def _append(self, record):
        if not self.active:
            raise IndexRecoveryRequired("Mutation outside index transaction")
        with self._db() as db:
            db.execute("INSERT INTO undo(data) VALUES (?)",
                       (json.dumps(record, ensure_ascii=False, allow_nan=False),))

    def before_points(self, store, ids=None, selector=None):
        if not self.active:
            raise IndexRecoveryRequired("Mutation outside index transaction")
        client = store.store.client
        name = store.config.collection_name
        if ids is not None:
            ids = list(dict.fromkeys(ids))
            for start in range(0, len(ids), 128):
                batch = ids[start:start + 128]
                old = client.retrieve(name, ids=batch, with_payload=True, with_vectors=True)
                self._record_points(name, batch, old)
        else:
            offset = None
            while True:
                old, offset = client.scroll(name, scroll_filter=selector, offset=offset,
                                            limit=128, with_payload=True, with_vectors=True)
                if old:
                    self._record_points(name, [point.id for point in old], old)
                if offset is None:
                    break

    def _record_points(self, name, ids, old):
        points = [{"id": p.id, "vector": p.vector, "payload": p.payload or {}} for p in old]
        if any(p["vector"] is None for p in points):
            raise RuntimeError("Journal requires complete point vectors")
        self._append({"kind": "points", "store": name, "ids": ids, "old": points})

    def before_manifest(self, path):
        path = Path(path).resolve()
        old = base64.b64encode(path.read_bytes()).decode("ascii") if path.exists() else None
        self._append({"kind": "file", "path": str(path), "old": old})

    def _undo(self, record):
        if record["kind"] == "points":
            from qdrant_client import models

            store = self.stores[record["store"]]
            client, name = store.store.client, store.config.collection_name
            old = record["old"]
            if old:
                client.upsert(name, points=[models.PointStruct(**point) for point in old], wait=True)
            original = {point["id"] for point in old}
            inserted = [point_id for point_id in record["ids"] if point_id not in original]
            if inserted:
                client.delete(name, models.PointIdsList(points=inserted), wait=True)
        elif record["kind"] == "file":
            path = Path(record["path"])
            if record["old"] is None:
                if path.exists():
                    path.unlink()
                    _sync_directory(path.parent)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".rollback-")
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(base64.b64decode(record["old"]))
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp, path)
                    _sync_directory(path.parent)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
        else:
            raise ValueError("Unknown undo record")

    def _clear(self):
        with self._db() as db:
            db.execute("DELETE FROM undo")
            db.execute("DELETE FROM tx")

    def commit(self):
        if not self.active:
            raise RuntimeError("No active transaction")
        self._clear()
        self.active = False

    def recover(self):
        self.blocked = True
        self.active = False
        with self._db() as db:
            tx = db.execute("SELECT identity FROM tx").fetchall()
            if not tx:
                if db.execute("SELECT COUNT(*) FROM undo").fetchone()[0]:
                    raise IndexRecoveryRequired("Orphaned undo records")
                self.blocked = False
                return False
            if tx != [(self.identity,)]:
                raise IndexRecoveryRequired("Journal collection topology does not match")
            # Read in reverse order, one batch at a time. Keep ALL undo records
            # until successful completion so retry after another crash is safe.
            for (data,) in db.execute("SELECT data FROM undo ORDER BY seq DESC"):
                self._undo(json.loads(data))
        self._clear()
        self.blocked = False
        return True
