"""Offline restore and online SQLite catalog snapshots; trusted local storage."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from src.core.knowledge_catalog import KnowledgeCatalog, MAX_CONTENT_BYTES


def _connect_readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def verify_catalog_file(path):
    """Check SQLite structure, references, desired state and all original bytes."""
    from contextlib import closing
    with closing(_connect_readonly(path)) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise RuntimeError("SQLite integrity check failed")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError("Catalog foreign key check failed")
        if db.execute("""
            SELECT 1 FROM documents d LEFT JOIN versions v
            ON d.logical_key=v.logical_key AND d.revision=v.revision
            WHERE v.logical_key IS NULL LIMIT 1
        """).fetchone():
            raise RuntimeError("Missing current version")
        if db.execute("""
            SELECT 1 FROM index_outbox o JOIN documents d ON o.logical_key=d.logical_key
            WHERE o.revision<>d.revision OR o.archived<>d.archived LIMIT 1
        """).fetchone():
            raise RuntimeError("Outbox desired state mismatch")
        for digest, content in db.execute("SELECT digest,content FROM blobs"):
            if sha256(content).hexdigest() != digest:
                raise RuntimeError("Catalog blob checksum mismatch")
        for (metadata,) in db.execute("SELECT metadata FROM versions"):
            if not isinstance(json.loads(metadata), dict):
                raise RuntimeError("Invalid catalog metadata")
        return {"documents": db.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                "versions": db.execute("SELECT COUNT(*) FROM versions").fetchone()[0],
                "pending": db.execute("SELECT COUNT(*) FROM index_outbox").fetchone()[0]}


def _copy_database(source, destination):
    """Publish an independently verified snapshot without overwriting any file."""
    from contextlib import closing
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".catalog-snapshot-", dir=destination.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        with closing(_connect_readonly(source)) as origin, closing(sqlite3.connect(temp)) as target:
            origin.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")
        report = verify_catalog_file(temp)
        with temp.open("rb") as handle:
            os.fsync(handle.fileno())
        # Exclusive publication; hard link avoids replacing a concurrent file.
        os.link(temp, destination)
        if os.name != "nt":
            directory = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        return report
    finally:
        temp.unlink(missing_ok=True)


def backup_catalog(catalog, destination):
    """Online consistent catalog snapshot, including outbox and receipts."""
    return _copy_database(catalog.path, destination)


def restore_catalog(snapshot, destination_root):
    """Restore to a new directory only; preserve ID and index binding.

    Stop original catalog/worker first before attaching a restored copy to
    the same target. Reconcile against Qdrant before serving.
    """
    root = Path(destination_root)
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    _copy_database(snapshot, root / "knowledge-v2.sqlite3")
    return KnowledgeCatalog(root)


def plan_legacy_migration(library_dir):
    """Read-only manifest audit. Reject escaped paths and mismatched checksums."""
    root = Path(library_dir).resolve()
    manifest = root / ".rag_library_manifest.json"
    if manifest.is_symlink():
        raise ValueError("Symlink manifest is not supported")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    records = data["documents"]
    if not isinstance(records, dict):
        raise ValueError("Invalid legacy manifest")
    rows = []
    for old_id, record in sorted(records.items()):
        try:
            path = Path(record["library_path"])
            path = (root / path if not path.is_absolute() else path).resolve(strict=True)
            key = path.relative_to(root).as_posix()
            if not path.is_file() or path.stat().st_size > MAX_CONTENT_BYTES:
                raise ValueError("Invalid file or size")
            digest = sha256(path.read_bytes()).hexdigest()
            if digest != record["sha256"]:
                raise ValueError("Checksum mismatch")
            rows.append({"old_id": old_id, "logical_key": key, "sha256": digest, "status": "ready"})
        except (KeyError, TypeError, ValueError, OSError) as error:
            rows.append({"old_id": old_id, "status": "blocked", "reason": type(error).__name__ + ": " + str(error)})
    # Duplicate target paths are ambiguous and require explicit operator choice.
    counts = {}
    for row in rows:
        if row["status"] == "ready":
            key = row["logical_key"]
            counts[key] = counts.get(key, 0) + 1
    for row in rows:
        if row["status"] == "ready" and counts[row["logical_key"]] > 1:
            row.update(status="blocked", reason="Duplicate logical key")
    return rows
