"""Shared recovery test fixtures; import through the tests package."""
import sqlite3

from src.core.disaster_recovery import JOBS, JOURNAL, LOCK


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


