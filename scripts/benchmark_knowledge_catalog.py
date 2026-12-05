"""Isolated synthetic catalog/outbox scale acceptance, not a vector benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

import numpy as np

from src.core.index_outbox import IndexOutboxWorker
from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_recovery import backup_catalog, restore_catalog


class MemorySink:
    """Idempotent in-memory desired-state sink; deliberately no embedding calls."""
    def __init__(self):
        self.state = {}

    def replace(self, event, content):
        self.state[event["logical_key"]] = (event["revision"], event["sha256"])

    def remove(self, event):
        self.state.pop(event["logical_key"], None)


def drain_all(catalog, sink):
    worker = IndexOutboxWorker(catalog, sink)
    total = 0
    while True:
        count = worker.drain(limit=1000)
        total += count
        if not count:
            return total


def run(size, workers, root):
    catalog = KnowledgeCatalog(root / "catalog")
    # Every 10 logical documents share one blob. Distinct keys remain distinct.
    def write(i):
        start = time.perf_counter()
        catalog.put(f"doc-{i:09d}.txt", f"Vietnamese knowledge group {i // 10}".encode(),
                    category="even" if i % 2 == 0 else "odd")
        return (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    durations = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for base in range(0, size, 1000):
            durations.extend(pool.map(write, range(base, min(base + 1000, size))))
    ingest = time.perf_counter() - start
    if catalog.pending_index_count() != size:
        raise RuntimeError("Initial outbox count mismatch")
    sample = min(size // 2, 100)
    for i in range(sample):
        catalog.put(f"doc-{i:09d}.txt", f"revised {i}".encode(), category="even" if i % 2 == 0 else "odd")
    for i in range(sample, 2 * sample):
        if not catalog.archive(f"doc-{i:09d}.txt"):
            raise RuntimeError("Archive failed")
    if catalog.pending_index_count() != size:
        raise RuntimeError("Outbox coalescing mismatch")
    start = time.perf_counter()
    snapshot = root / "backup.sqlite3"
    counts = backup_catalog(catalog, snapshot)
    backup_seconds = time.perf_counter() - start
    if counts != {"documents": size, "versions": size + sample, "pending": size}:
        raise RuntimeError("Snapshot count mismatch")
    start = time.perf_counter()
    restored = restore_catalog(snapshot, root / "restored")
    restore_seconds = time.perf_counter() - start
    if restored.catalog_id != catalog.catalog_id or restored.pending_index_count() != size:
        raise RuntimeError("Restore identity or pending state mismatch")
    sink = MemorySink()
    start = time.perf_counter()
    processed = drain_all(restored, sink)
    drain_seconds = time.perf_counter() - start
    if processed != size or restored.pending_index_count() or len(sink.state) != size - sample:
        raise RuntimeError("Outbox replay mismatch")
    start = time.perf_counter()
    after, active, pages = "", 0, []
    while True:
        begin = time.perf_counter()
        rows = restored.list_active(limit=1000, after=after)
        pages.append((time.perf_counter() - begin) * 1000)
        if not rows:
            break
        for row in rows:
            if sink.state.get(row["logical_key"]) != (row["revision"], row["sha256"]):
                raise RuntimeError("Replayed document state differs from catalog")
        active += len(rows)
        after = rows[-1]["logical_key"]
    list_seconds = time.perf_counter() - start
    if active != size - sample:
        raise RuntimeError("Active count mismatch")
    observed = {key: {value} for key, value in sink.state.items()}
    start = time.perf_counter()
    if restored.reconcile_index_state(observed) != {"queued": 0, "orphan_keys": []}:
        raise RuntimeError("Unexpected reconciliation drift")
    reconcile_seconds = time.perf_counter() - start
    missing_key = next(iter(observed))
    del observed[missing_key]
    if restored.reconcile_index_state(observed)["queued"] != 1:
        raise RuntimeError("Missing desired state not queued")
    if drain_all(restored, sink) != 1 or restored.pending_index_count():
        raise RuntimeError("Repair replay failed")
    from contextlib import closing
    with closing(sqlite3.connect(restored.path)) as db:
        blobs = db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0]
        if blobs != (size + 9) // 10 + sample:
            raise RuntimeError("Blob deduplication mismatch")
    import resource
    return {"documents": size, "workers": workers, "active": active, "versions": size + sample,
            "unique_blobs": blobs, "updated": sample, "archived": sample, "events_replayed": processed,
            "ingest_seconds": ingest, "ingest_docs_per_second": size / ingest,
            "put_p95_ms": float(np.percentile(durations, 95)),
            "outbox_drain_seconds": drain_seconds, "outbox_events_per_second": processed / drain_seconds,
            "list_seconds": list_seconds, "page_p95_ms": float(np.percentile(pages, 95)),
            "backup_seconds": backup_seconds, "restore_seconds": restore_seconds,
            "reconcile_seconds": reconcile_seconds, "snapshot_bytes": snapshot.stat().st_size,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "passed": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, choices=(10000, 50000, 100000), required=True)
    parser.add_argument("--workers", type=int, choices=(1, 8), default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("GITHUB_ACTIONS") != "true" or os.getenv("RAG_LOAD_TEST_ISOLATED") != "1":
        raise RuntimeError("Run only in isolated GitHub Actions")
    report = {"scope": "synthetic_catalog_and_memory_sink", "passed": False}
    try:
        with tempfile.TemporaryDirectory(prefix="knowledge-scale-") as tmp:
            report.update(run(args.documents, args.workers, Path(tmp)))
    finally:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
