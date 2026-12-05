"""Offline restore and online SQLite catalog snapshots; trusted local storage."""
from hashlib import sha256
import json
import hmac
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


def execute_legacy_migration(library_dir, destination_root, approved_plan):
    """Import an explicitly approved clean plan into a NEW catalog.

    Stage all imports privately before publishing the verified database.
    Legacy files/manifest are read-only. No vector mutations are performed.
    """
    from src.core.knowledge_ingestion import ingest_document

    root = Path(library_dir).resolve()
    destination = Path(destination_root).resolve()
    if destination == root or root in destination.parents:
        raise ValueError("Migration destination must be outside legacy library")
    if Path(destination_root).exists() or Path(destination_root).is_symlink():
        raise FileExistsError(destination_root)
    current = plan_legacy_migration(root)
    if current != approved_plan or any(row["status"] != "ready" for row in current):
        raise ValueError("Migration plan changed or contains blocked entries")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".knowledge-migration-", dir=destination.parent) as staging:
        staged = KnowledgeCatalog(Path(staging) / "catalog")
        for row in current:
            path = (root / row["logical_key"]).resolve(strict=True)
            if path.relative_to(root).as_posix() != row["logical_key"]:
                raise ValueError("Migration path changed")
            with path.open("rb") as handle:
                content = handle.read(MAX_CONTENT_BYTES + 1)
            if len(content) > MAX_CONTENT_BYTES or sha256(content).hexdigest() != row["sha256"]:
                raise ValueError("Migration source changed")
            ingest_document(staged, row["logical_key"], content,
                            metadata={"legacy_id": row["old_id"]})
        # Recheck the manifest and source hashes before publishing.
        if plan_legacy_migration(root) != current:
            raise ValueError("Migration source changed during import")
        destination.mkdir(mode=0o700, exist_ok=False)
        _copy_database(staged.path, destination / "knowledge-v2.sqlite3")
    return KnowledgeCatalog(destination)


def _signing_key(key):
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("Backup signing key must be at least 32 bytes")
    return key


def _file_digest(path):
    digest = sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _manifest_bytes(manifest):
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def backup_authenticated(catalog, bundle_root, key):
    """Write a signed catalog-only snapshot to a new trusted directory."""
    key = _signing_key(key)
    root = Path(bundle_root)
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    snapshot = root / "catalog.sqlite3"
    report = backup_catalog(catalog, snapshot)
    digest, size = _file_digest(snapshot)
    manifest = {"format": 1, "sha256": digest, "bytes": size,
                "catalog_id": catalog.catalog_id, "counts": report}
    signature = hmac.new(key, _manifest_bytes(manifest), sha256).hexdigest()
    with (root / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({"manifest": manifest, "hmac_sha256": signature}, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    if os.name != "nt":
        directory = os.open(root, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    return manifest


def restore_authenticated(bundle_root, destination_root, key):
    """Authenticate and hash a private snapshot copy BEFORE SQLite opens it."""
    key = _signing_key(key)
    bundle = Path(bundle_root)
    manifest_path = bundle / "manifest.json"
    snapshot = bundle / "catalog.sqlite3"
    if manifest_path.is_symlink() or snapshot.is_symlink():
        raise ValueError("Symlink backup files are not supported")
    with manifest_path.open("rb") as handle:
        encoded = handle.read(65537)
    if len(encoded) > 65536:
        raise ValueError("Backup manifest too large")
    envelope = json.loads(encoded)
    manifest = envelope["manifest"]
    signature = envelope["hmac_sha256"]
    expected = hmac.new(key, _manifest_bytes(manifest), sha256).hexdigest()
    if not isinstance(signature, str) or not hmac.compare_digest(signature, expected):
        raise ValueError("Backup authentication failed")
    if manifest["format"] != 1 or type(manifest["bytes"]) is not int or manifest["bytes"] < 0:
        raise ValueError("Unsupported backup manifest")
    with tempfile.TemporaryDirectory(prefix="knowledge-verified-") as tmp:
        private = Path(tmp) / "catalog.sqlite3"
        # Bound the copy to the authenticated size and verify the copied bytes,
        # not the mutable source pathname. No source WAL is used.
        with snapshot.open("rb") as origin, private.open("xb") as target:
            remaining = manifest["bytes"]
            while remaining:
                block = origin.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError("Backup size mismatch")
                target.write(block)
                remaining -= len(block)
            if origin.read(1):
                raise ValueError("Backup size mismatch")
        if _file_digest(private) != (manifest["sha256"], manifest["bytes"]):
            raise ValueError("Backup checksum mismatch")
        if verify_catalog_file(private) != manifest["counts"]:
            raise ValueError("Backup counts mismatch")
        from contextlib import closing
        with closing(_connect_readonly(private)) as db:
            identity = db.execute("SELECT value FROM catalog_settings WHERE name='catalog_id'").fetchone()
            if identity != (manifest["catalog_id"],):
                raise ValueError("Backup catalog identity mismatch")
        return restore_catalog(private, destination_root)
