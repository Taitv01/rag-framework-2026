"""Opt-in durable knowledge catalog; no implicit migration or vector writes."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import uuid
from datetime import datetime, timezone

MAX_CONTENT_BYTES = 32 * 1024 * 1024


class KnowledgeCatalog:
    """Logical document identities, immutable versions and deduplicated blobs.

    SQLite commits bytes and metadata together. The database must be on a
    trusted local filesystem; callers supply stable logical keys, not paths.
    """

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root / "knowledge-v2.sqlite3"
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS blobs (
                    digest TEXT PRIMARY KEY, content BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    logical_key TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                    archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0,1))
                );
                CREATE TABLE IF NOT EXISTS versions (
                    logical_key TEXT NOT NULL REFERENCES documents(logical_key),
                    revision INTEGER NOT NULL,
                    digest TEXT NOT NULL REFERENCES blobs(digest),
                    category TEXT NOT NULL, metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(logical_key, revision)
                );
                CREATE INDEX IF NOT EXISTS versions_category ON versions(category);
            """)
            # A stable identity survives moving the catalog directory.
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS catalog_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO catalog_settings VALUES ('catalog_id', ?)", (uuid.uuid4().hex,))
            self.catalog_id = db.execute("SELECT value FROM catalog_settings WHERE name='catalog_id'").fetchone()[0]
            db.commit()
            # Migrate existing catalogs once; enqueue their current desired state.
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='index_outbox'").fetchone():
                db.execute("""
                    CREATE TABLE index_outbox (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        logical_key TEXT NOT NULL UNIQUE REFERENCES documents(logical_key),
                        revision INTEGER NOT NULL,
                        archived INTEGER NOT NULL CHECK(archived IN (0,1))
                    )
                """)
                db.execute("""
                    INSERT INTO index_outbox(logical_key,revision,archived)
                    SELECT logical_key,revision,archived FROM documents
                """)

            db.execute("""
                CREATE TABLE IF NOT EXISTS index_receipts (
                    logical_key TEXT PRIMARY KEY REFERENCES documents(logical_key),
                    revision INTEGER NOT NULL,
                    digest TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL CHECK(chunk_count > 0),
                    fingerprint TEXT NOT NULL
                )
            """)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _key(value):
        if not isinstance(value, str) or not value.strip() or len(value) > 1024 or "\x00" in value:
            raise ValueError("Invalid logical key")
        return value

    def put(self, logical_key, content, category="chung", metadata=None):
        """Add a version atomically; exact repeated inputs are idempotent."""
        key = self._key(logical_key)
        if not isinstance(content, bytes) or len(content) > MAX_CONTENT_BYTES:
            raise ValueError("Content must be bytes, at most 32 MiB")
        if not isinstance(category, str) or not category.strip() or len(category) > 256:
            raise ValueError("Invalid category")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Metadata must be a dictionary")
        encoded = json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if len(encoded.encode("utf-8")) > 65536:
            raise ValueError("Metadata too large")
        digest = sha256(content).hexdigest()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("""
                SELECT d.archived, v.* FROM documents d JOIN versions v
                ON d.logical_key=v.logical_key AND d.revision=v.revision
                WHERE d.logical_key=?
            """, (key,)).fetchone()
            if (current is not None and not current["archived"]
                    and (current["digest"], current["category"], current["metadata"])
                    == (digest, category, encoded)):
                return self._record(current)
            revision = 1 if current is None else current["revision"] + 1
            db.execute("INSERT OR IGNORE INTO blobs VALUES (?,?)", (digest, content))
            db.execute("""
                INSERT INTO documents(logical_key,revision,archived) VALUES (?,?,0)
                ON CONFLICT(logical_key) DO UPDATE SET revision=excluded.revision, archived=0
            """, (key, revision))
            db.execute("INSERT INTO versions VALUES (?,?,?,?,?,?)",
                       (key, revision, digest, category, encoded,
                        datetime.now(timezone.utc).isoformat()))
            self._enqueue(db, key, revision, False)
            row = db.execute("SELECT * FROM versions WHERE logical_key=? AND revision=?",
                             (key, revision)).fetchone()
            return self._record(row)

    @staticmethod
    def _record(row):
        return {"logical_key": row["logical_key"], "revision": row["revision"],
                "sha256": row["digest"], "category": row["category"],
                "metadata": json.loads(row["metadata"]), "created_at": row["created_at"]}

    def history(self, logical_key):
        with self._db() as db:
            rows = db.execute("SELECT * FROM versions WHERE logical_key=? ORDER BY revision",
                              (self._key(logical_key),)).fetchall()
            return [self._record(row) for row in rows]

    def read(self, logical_key, revision=None):
        """Read active latest or explicit historical version; verify SHA-256."""
        key = self._key(logical_key)
        with self._db() as db:
            if revision is None:
                row = db.execute("""
                    SELECT b.digest,b.content FROM documents d JOIN versions v
                    ON d.logical_key=v.logical_key AND d.revision=v.revision
                    JOIN blobs b ON b.digest=v.digest
                    WHERE d.logical_key=? AND d.archived=0
                """, (key,)).fetchone()
            else:
                row = db.execute("""
                    SELECT b.digest,b.content FROM versions v JOIN blobs b ON b.digest=v.digest
                    WHERE v.logical_key=? AND v.revision=?
                """, (key, revision)).fetchone()
            if row is None:
                raise KeyError(key)
            if sha256(row["content"]).hexdigest() != row["digest"]:
                raise RuntimeError("Knowledge blob integrity mismatch")
            return row["content"]

    def archive(self, logical_key):
        """Hide a document from active reads/listings; retain version history."""
        key = self._key(logical_key)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("UPDATE documents SET archived=1 WHERE logical_key=? AND archived=0",
                                (key,))
            if cursor.rowcount != 1:
                return False
            revision = db.execute("SELECT revision FROM documents WHERE logical_key=?", (key,)).fetchone()[0]
            self._enqueue(db, key, revision, True)
            return True

    @staticmethod
    def _enqueue(db, key, revision, archived):
        # Coalesce superseded desired states, with a new monotonic event ID.
        db.execute("INSERT OR REPLACE INTO index_outbox(logical_key,revision,archived) VALUES (?,?,?)",
                   (key, revision, int(archived)))

    def next_index_event(self):
        """Return oldest pending desired state, without acknowledging it."""
        with self._db() as db:
            row = db.execute("""
                SELECT o.event_id,o.archived,v.* FROM index_outbox o JOIN versions v
                ON o.logical_key=v.logical_key AND o.revision=v.revision
                ORDER BY o.event_id LIMIT 1
            """).fetchone()
            if row is None:
                return None
            return {**self._record(row), "event_id": row["event_id"], "archived": bool(row["archived"])}

    def next_index_batch(self, limit=32, max_bytes=64 * 1024 * 1024):
        """Bounded pending-event snapshot; content is read separately by revision."""
        if type(limit) is not int or not 1 <= limit <= 128 or max_bytes < MAX_CONTENT_BYTES:
            raise ValueError("Invalid batch bounds")
        with self._db() as db:
            rows = db.execute("""
                SELECT o.event_id,o.archived,v.*,length(b.content) AS content_bytes
                FROM index_outbox o JOIN versions v
                ON o.logical_key=v.logical_key AND o.revision=v.revision
                JOIN blobs b ON b.digest=v.digest ORDER BY o.event_id LIMIT ?
            """, (limit,)).fetchall()
            events, total = [], 0
            for row in rows:
                total += 0 if row["archived"] else row["content_bytes"]
                if total > max_bytes:
                    break
                events.append({**self._record(row), "event_id": row["event_id"],
                               "archived": bool(row["archived"])})
            return events

    def complete_index_batch(self, events, receipts):
        """Atomically record committed fingerprints and ACK only matching event IDs.

        A newer coalesced event must never be acknowledged by an older batch.
        Called only after the journaled sink has committed successfully.
        """
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            acknowledged = 0
            for event in events:
                key = event["logical_key"]
                current = db.execute("""
                    SELECT o.revision,o.archived,v.digest FROM index_outbox o JOIN versions v
                    ON o.logical_key=v.logical_key AND o.revision=v.revision
                    WHERE o.event_id=? AND o.logical_key=?
                """, (event["event_id"], key)).fetchone()
                if current is None:
                    continue
                if (current["revision"], bool(current["archived"]), current["digest"]) != (
                        event["revision"], event["archived"], event["sha256"]):
                    raise RuntimeError("Batch receipt does not match pending event")
                if event["archived"]:
                    db.execute("DELETE FROM index_receipts WHERE logical_key=?", (key,))
                else:
                    count, fingerprint = receipts[key]
                    if count <= 0 or not fingerprint:
                        raise ValueError("Missing batch index receipt")
                    db.execute("""
                        INSERT INTO index_receipts VALUES (?,?,?,?,?)
                        ON CONFLICT(logical_key) DO UPDATE SET revision=excluded.revision,
                        digest=excluded.digest, chunk_count=excluded.chunk_count, fingerprint=excluded.fingerprint
                    """, (key, event["revision"], event["sha256"], count, fingerprint))
                db.execute("DELETE FROM index_outbox WHERE event_id=?", (event["event_id"],))
                acknowledged += 1
            return acknowledged

    def acknowledge_index_event(self, event_id):
        """Compare-and-delete: a concurrent newer event must remain pending."""
        with self._db() as db:
            return db.execute("DELETE FROM index_outbox WHERE event_id=?", (event_id,)).rowcount == 1

    def pending_index_count(self):
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM index_outbox").fetchone()[0]

    def bind_index_target(self, identity):
        """Refuse accidental acknowledgement into a different vector topology."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO catalog_settings VALUES ('index_target', ?)", (identity,))
            target = db.execute("SELECT value FROM catalog_settings WHERE name='index_target'").fetchone()[0]
            if target != identity:
                raise ValueError("Catalog already bound to a different index target")

    def record_index_receipt(self, event, chunk_count, fingerprint):
        """Record committed index completeness only if the event is still current."""
        if chunk_count <= 0:
            raise ValueError("Cannot acknowledge an empty active index")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("""
                SELECT revision,archived FROM index_outbox WHERE event_id=? AND logical_key=?
            """, (event["event_id"], event["logical_key"])).fetchone()
            if current is None:
                return False
            if current["archived"] or current["revision"] != event["revision"]:
                raise RuntimeError("Index receipt does not match pending event")
            db.execute("""
                INSERT INTO index_receipts VALUES (?,?,?,?,?)
                ON CONFLICT(logical_key) DO UPDATE SET revision=excluded.revision,
                digest=excluded.digest, chunk_count=excluded.chunk_count, fingerprint=excluded.fingerprint
            """, (event["logical_key"], event["revision"], event["sha256"], chunk_count, fingerprint))
            return True

    def reconcile_index_state(self, observed, fingerprints=None):
        """Queue missing/stale desired states; report orphans without deleting them.

        observed maps logical keys to sets of (revision, digest) from the index.
        Existing pending events are preserved. Compare current state atomically.
        """
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("""
                SELECT d.logical_key,d.revision,d.archived,v.digest FROM documents d
                JOIN versions v ON d.logical_key=v.logical_key AND d.revision=v.revision
            """).fetchall()
            receipts = {row["logical_key"]: row for row in db.execute("SELECT * FROM index_receipts")}
            queued = 0
            for row in rows:
                key = row["logical_key"]
                expected = set() if row["archived"] else {(row["revision"], row["digest"])}
                complete = True
                if fingerprints is not None and not row["archived"]:
                    receipt = receipts.get(key)
                    complete = (receipt is not None
                                and receipt["revision"] == row["revision"]
                                and receipt["digest"] == row["digest"]
                                and fingerprints.get(key) == (receipt["chunk_count"], receipt["fingerprint"]))
                if observed.get(key, set()) == expected and complete:
                    continue
                if not db.execute("SELECT 1 FROM index_outbox WHERE logical_key=?", (key,)).fetchone():
                    self._enqueue(db, key, row["revision"], row["archived"])
                    queued += 1
            return {"queued": queued, "orphan_keys": sorted(set(observed) - {row["logical_key"] for row in rows})}

    def list_active(self, category=None, limit=100, after=""):
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Invalid page size")
        with self._db() as db:
            rows = db.execute("""
                SELECT v.* FROM documents d JOIN versions v
                ON d.logical_key=v.logical_key AND d.revision=v.revision
                WHERE d.archived=0 AND d.logical_key>? AND (? IS NULL OR v.category=?)
                ORDER BY d.logical_key LIMIT ?
            """, (after, category, category, limit)).fetchall()
            return [self._record(row) for row in rows]
