from hashlib import sha256
import json
import sqlite3

import pytest

from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_recovery import backup_catalog, restore_catalog, plan_legacy_migration


def test_backup_restore_pending_and_history(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "original")
    catalog.bind_index_target("target")
    catalog.put("a.txt", b"old")
    catalog.put("a.txt", b"new")
    event = catalog.next_index_event()
    catalog.record_index_receipt(event, 1, "fingerprint")
    snapshot = tmp_path / "backup.sqlite3"
    assert backup_catalog(catalog, snapshot) == {"documents": 1, "versions": 2, "pending": 1}
    catalog.put("a.txt", b"later")
    restored = restore_catalog(snapshot, tmp_path / "restored")
    assert restored.catalog_id == catalog.catalog_id
    assert restored.read("a.txt") == b"new"
    assert restored.read("a.txt", 1) == b"old"
    assert restored.next_index_event() == event
    restored.bind_index_target("target")
    with pytest.raises(ValueError):
        restored.bind_index_target("different")
    with pytest.raises(FileExistsError):
        backup_catalog(catalog, snapshot)
    with pytest.raises(FileExistsError):
        restore_catalog(snapshot, tmp_path / "restored")
    with sqlite3.connect(restored.path) as db:
        assert db.execute("SELECT fingerprint FROM index_receipts").fetchone()[0] == "fingerprint"


def test_corrupt_backup_rejected(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog")
    catalog.put("a.txt", b"original")
    with sqlite3.connect(catalog.path) as db:
        db.execute("UPDATE blobs SET content=?", (b"damaged",))
    destination = tmp_path / "bad.sqlite3"
    with pytest.raises(RuntimeError, match="checksum"):
        backup_catalog(catalog, destination)
    assert not destination.exists()


def test_legacy_dry_run(tmp_path):
    root = tmp_path / "legacy"
    root.mkdir()
    good = root / "good.txt"
    good.write_bytes(b"good")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    manifest = root / ".rag_library_manifest.json"
    manifest.write_text(json.dumps({"documents": {
        "1": {"library_path": str(good), "sha256": sha256(b"good").hexdigest()},
        "2": {"library_path": str(outside), "sha256": sha256(b"outside").hexdigest()},
        "3": {"library_path": str(good), "sha256": "bad"},
    }}))
    before = manifest.read_bytes()
    rows = plan_legacy_migration(root)
    assert [row["status"] for row in rows] == ["ready", "blocked", "blocked"]
    assert manifest.read_bytes() == before
    assert not (root / "knowledge-v2.sqlite3").exists()


def test_migration_execute_and_changed_plan(tmp_path):
    from src.core.knowledge_recovery import execute_legacy_migration

    root = tmp_path / "legacy"
    root.mkdir()
    source = root / "a.txt"
    source.write_bytes(b"original")
    manifest = root / ".rag_library_manifest.json"
    manifest.write_text(json.dumps({"documents": {"old": {
        "library_path": str(source), "sha256": sha256(b"original").hexdigest()
    }}}))
    plan = plan_legacy_migration(root)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="plan changed"):
        execute_legacy_migration(root, tmp_path / "migrated", plan)
    assert not (tmp_path / "migrated").exists()
    source.write_bytes(b"original")
    original_manifest = manifest.read_bytes()
    catalog = execute_legacy_migration(root, tmp_path / "migrated", plan)
    assert catalog.read("a.txt") == b"original"
    assert catalog.history("a.txt")[0]["metadata"]["user"]["legacy_id"] == "old"
    assert catalog.pending_index_count() == 1
    assert manifest.read_bytes() == original_manifest
    assert source.read_bytes() == b"original"
    with pytest.raises(FileExistsError):
        execute_legacy_migration(root, tmp_path / "migrated", plan)


def test_authenticated_backup_tampering(tmp_path):
    from src.core.knowledge_recovery import backup_authenticated, restore_authenticated

    catalog = KnowledgeCatalog(tmp_path / "source")
    catalog.put("a.txt", b"original")
    key = b"k" * 32
    bundle = tmp_path / "bundle"
    backup_authenticated(catalog, bundle, key)
    restored = restore_authenticated(bundle, tmp_path / "restore", key)
    assert restored.read("a.txt") == b"original"
    assert restored.catalog_id == catalog.catalog_id
    with pytest.raises(ValueError, match="authentication"):
        restore_authenticated(bundle, tmp_path / "wrong-key", b"x" * 32)
    path = bundle / "catalog.sqlite3"
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        restore_authenticated(bundle, tmp_path / "tampered", key)
    assert not (tmp_path / "tampered").exists()
