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
