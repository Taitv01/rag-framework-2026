"""Bundle integrity, offline guardrails and real two-node snapshot recovery."""
import json
import os
import sqlite3
from time import monotonic

import pytest

from src.core.disaster_recovery import (
    JOBS, JOURNAL, LOCK, QdrantSnapshots, backup, restore, verify,
)


def state(root):
    root.mkdir()
    with sqlite3.connect(root / JOURNAL) as db:
        db.execute("CREATE TABLE tx (identity TEXT)")
        db.execute("CREATE TABLE undo (seq INTEGER PRIMARY KEY, data TEXT)")
    (root / LOCK).touch()
    (root / JOBS).write_text("[]")
    (root / "manifest.json").write_text('{"document":"checkpoint"}')


class FakeQdrant:
    def __init__(self, names=()):
        self.names = sorted(names)
        self.uploads = []

    def topology(self):
        return "test-version", sorted(self.names)

    def fingerprint(self, name):
        return {"count": 1, "payload_sha256": "a" * 64}

    def download(self, name, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())

    def upload(self, name, path, checksum):
        self.uploads.append(name)
        self.names.append(name)


def test_backup_verify_restore_and_no_overwrite(tmp_path):
    source, bundle, target = [tmp_path / name for name in ("data", "backup", "restored")]
    state(source)
    backup(source, bundle, FakeQdrant(["main", "main__cards"]))
    manifest = verify(bundle)
    assert len(manifest["collections"]) == 2
    destination = FakeQdrant()
    restore(bundle, target, destination)
    assert destination.uploads == ["main", "main__cards"]
    assert (target / "manifest.json").read_bytes() == (source / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="New destination"):
        restore(bundle, target, destination)
    with pytest.raises(ValueError, match="must be empty"):
        restore(bundle, tmp_path / "other", destination)


def test_checksum_rejected_before_remote_mutation(tmp_path):
    source, bundle = tmp_path / "data", tmp_path / "bundle"
    state(source)
    backup(source, bundle, FakeQdrant(["main"]))
    (bundle / "snapshots/0000.snapshot").write_bytes(b"corrupted")
    target = FakeQdrant()
    with pytest.raises(ValueError, match="Checksum"):
        restore(bundle, tmp_path / "restored", target)
    assert target.uploads == []


@pytest.mark.parametrize("failure", ["pending", "journal", "symlink", "lease"])
def test_backup_refuses_unsafe_source(tmp_path, failure):
    source = tmp_path / "data"
    state(source)
    lease = None
    try:
        if failure == "pending":
            (source / JOBS).write_text(json.dumps([{"status": "running"}]))
        elif failure == "journal":
            with sqlite3.connect(source / JOURNAL) as db:
                db.execute("INSERT INTO tx VALUES ('unfinished')")
        elif failure == "symlink":
            (source / "unsafe").symlink_to(source / JOBS)
        else:
            import fcntl
            lease = (source / LOCK).open("r+b")
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError):
            backup(source, tmp_path / "bundle", FakeQdrant(["main"]))
        assert not (tmp_path / "bundle").exists()
    finally:
        if lease:
            lease.close()


@pytest.mark.skipif(not (os.getenv("DR_SOURCE_URL") and os.getenv("DR_TARGET_URL")),
                    reason="requires two dedicated empty Qdrant servers")
def test_real_snapshot_recovery(tmp_path):
    source = QdrantSnapshots(os.environ["DR_SOURCE_URL"])
    target = QdrantSnapshots(os.environ["DR_TARGET_URL"])
    try:
        assert source.topology()[1] == target.topology()[1] == []
        for name in ("main", "main__cards", "main__graph", "main__communities"):
            source.result("PUT", f"/collections/{name}",
                          json={"vectors": {"size": 3, "distance": "Cosine"}})
            source.result("PUT", f"/collections/{name}/points", params={"wait": "true"},
                          json={"points": [{"id": 1, "vector": [1, 0, 0],
                                            "payload": {"content": "recovery " + name}}]})
        from src.core.encrypted_backup import backup_encrypted, restore_encrypted
        data, envelope, restored, staging = [
            tmp_path / n for n in ("data", "backup.enc", "restored", "staging")]
        state(data)
        staging.mkdir(mode=0o700)
        key = os.urandom(32)
        started = monotonic()
        manifest = backup_encrypted(data, envelope, source, key, staging)
        backup_seconds = monotonic() - started
        started = monotonic()
        restore_encrypted(envelope, restored, target, key, staging)
        restore_seconds = monotonic() - started
        print(json.dumps({"backup_seconds": round(backup_seconds, 3),
                          "restore_seconds": round(restore_seconds, 3),
                          "encrypted_bytes": envelope.stat().st_size,
                          "checkpoint_created_at": manifest["created_at"]}))
        assert not list(staging.iterdir())
        assert len(manifest["collections"]) == 4
        for row in manifest["collections"]:
            name = row["name"]
            assert source.fingerprint(name) == target.fingerprint(name)
            result = target.result("POST", f"/collections/{name}/points/query",
                                   json={"query": [1, 0, 0], "limit": 1, "with_payload": True})
            assert result["points"][0]["id"] == 1
            assert result["points"][0]["payload"]["content"] == "recovery " + name
        assert (restored / "manifest.json").read_bytes() == (data / "manifest.json").read_bytes()
    finally:
        source.close()
        target.close()
