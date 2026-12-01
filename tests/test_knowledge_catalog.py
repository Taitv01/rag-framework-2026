from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest

from src.core.knowledge_catalog import KnowledgeCatalog


def test_versions_dedup_and_archive(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    first = catalog.put("a/report.txt", b"first", "finance", {"revision": 999})
    assert first["revision"] == 1
    assert catalog.put("a/report.txt", b"first", "finance", {"revision": 999}) == first
    assert catalog.put("b/report.txt", b"first")["revision"] == 1
    second = catalog.put("a/report.txt", b"second", "finance")
    assert second["revision"] == 2
    assert catalog.read("a/report.txt", 1) == b"first"
    assert catalog.read("a/report.txt") == b"second"
    assert catalog.archive("a/report.txt")
    assert not catalog.archive("a/report.txt")
    with pytest.raises(KeyError):
        catalog.read("a/report.txt")
    assert catalog.read("a/report.txt", 2) == b"second"
    reopened = KnowledgeCatalog(tmp_path)
    assert len(reopened.history("a/report.txt")) == 2
    assert [r["logical_key"] for r in reopened.list_active()] == ["b/report.txt"]
    assert reopened.put("a/report.txt", b"second", "finance")["revision"] == 3
    with sqlite3.connect(reopened.path) as db:
        assert db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 2


def test_concurrent_writers_and_idempotency(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda i: catalog.put("shared", str(i).encode()), range(24)))
    assert sorted(row["revision"] for row in rows) == list(range(1, 25))
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda _: catalog.put("same", b"same"), range(24)))
    assert {row["revision"] for row in rows} == {1}
    assert len(catalog.history("shared")) == 24


def test_atomic_failure_and_integrity(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    catalog.put("a", b"old")
    with sqlite3.connect(catalog.path) as db:
        db.execute("CREATE TRIGGER fail_version BEFORE INSERT ON versions BEGIN SELECT RAISE(ABORT, 'injected'); END")
    with pytest.raises(sqlite3.IntegrityError):
        catalog.put("a", b"new")
    assert catalog.read("a") == b"old"
    assert len(catalog.history("a")) == 1
    with sqlite3.connect(catalog.path) as db:
        assert db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 1
        db.execute("UPDATE blobs SET content=?", (b"damaged",))
    with pytest.raises(RuntimeError, match="integrity"):
        catalog.read("a")


def test_validation_and_pagination(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    for key in ("a", "b", "c"):
        catalog.put(key, key.encode(), category="one" if key != "c" else "two")
    assert [r["logical_key"] for r in catalog.list_active("one", limit=1)] == ["a"]
    assert [r["logical_key"] for r in catalog.list_active("one", after="a")] == ["b"]
    with pytest.raises(ValueError):
        catalog.put("", b"bad")
    with pytest.raises(ValueError):
        catalog.put("a", b"bad", metadata={"bad": float("nan")})
