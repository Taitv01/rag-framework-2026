"""Durable outbox and replay with an idempotent in-memory sink."""
import sqlite3

import pytest

from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.index_outbox import IndexOutboxWorker, consumer_lock


class Sink:
    def __init__(self):
        self.state = {}
        self.calls = 0

    def replace(self, event, content):
        self.calls += 1
        self.state[event["logical_key"]] = (event["revision"], content)

    def remove(self, event):
        self.state.pop(event["logical_key"], None)


def test_coalescing_archive_and_restart(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    catalog.put("a", b"1")
    catalog.put("a", b"2")
    catalog.put("a", b"2")
    assert catalog.pending_index_count() == 1
    sink = Sink()
    worker = IndexOutboxWorker(KnowledgeCatalog(tmp_path), sink)
    assert worker.drain() == 1
    assert sink.state == {"a": (2, b"2")}
    assert KnowledgeCatalog(tmp_path).pending_index_count() == 0
    catalog.archive("a")
    assert worker.drain() == 1
    assert not sink.state
    catalog.put("a", b"3")
    assert worker.drain() == 1
    assert sink.state == {"a": (3, b"3")}


def test_retry_and_new_event_not_lost(tmp_path, monkeypatch):
    catalog = KnowledgeCatalog(tmp_path)
    catalog.put("a", b"1")
    sink = Sink()
    worker = IndexOutboxWorker(catalog, sink)
    ack = catalog.acknowledge_index_event

    def crash(_):
        raise RuntimeError("after sink commit")
    monkeypatch.setattr(catalog, "acknowledge_index_event", crash)
    with pytest.raises(RuntimeError, match="after sink"):
        worker.drain()
    assert catalog.pending_index_count() == 1
    monkeypatch.setattr(catalog, "acknowledge_index_event", ack)
    assert worker.drain() == 1
    assert sink.calls == 2 and catalog.pending_index_count() == 0
    catalog.put("a", b"2")
    original = sink.replace

    def concurrent_update(event, content):
        original(event, content)
        catalog.put("a", b"3")
    monkeypatch.setattr(sink, "replace", concurrent_update)
    assert worker.drain(limit=1) == 1
    assert catalog.pending_index_count() == 1
    monkeypatch.setattr(sink, "replace", original)
    assert worker.drain() == 1
    assert sink.state == {"a": (3, b"3")}


def test_enqueue_failure_rolls_back_catalog(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    catalog.put("a", b"old")
    with sqlite3.connect(catalog.path) as db:
        db.execute("CREATE TRIGGER fail_outbox BEFORE INSERT ON index_outbox BEGIN SELECT RAISE(ABORT, 'injected'); END")
    with pytest.raises(sqlite3.IntegrityError):
        catalog.put("a", b"new")
    with pytest.raises(sqlite3.IntegrityError):
        catalog.archive("a")
    assert catalog.read("a") == b"old"
    assert len(catalog.history("a")) == 1
    assert catalog.next_index_event()["revision"] == 1


def test_second_consumer_rejected(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    with consumer_lock(catalog.root / ".index-consumer.lock"):
        with pytest.raises(OSError):
            IndexOutboxWorker(catalog, Sink()).drain()


def test_existing_catalog_backfill_once(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    catalog.put("a", b"old")
    with sqlite3.connect(catalog.path) as db:
        db.execute("DROP TABLE index_outbox")
    migrated = KnowledgeCatalog(tmp_path)
    assert migrated.pending_index_count() == 1
    IndexOutboxWorker(migrated, Sink()).drain()
    assert KnowledgeCatalog(tmp_path).pending_index_count() == 0
