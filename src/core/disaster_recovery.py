"""Offline, single-node Qdrant checkpoint bundles; never overwrite a live target."""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import httpx

JOURNAL = "index-journal.sqlite3"
JOBS = "ingest-jobs.json"
LOCK = JOURNAL + ".lock"
NAME = re.compile(r"[A-Za-z0-9_-]{1,200}")
CHUNK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            sha.update(block)
            size += len(block)
    return {"sha256": sha.hexdigest(), "size": size}


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_file(path, blocks):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        for block in blocks:
            stream.write(block)
        stream.flush()
        os.fsync(stream.fileno())


def copy_file(source, destination):
    with source.open("rb") as stream:
        write_file(destination, iter(lambda: stream.read(CHUNK), b""))


def files_under(root):
    require(root.is_dir() and not root.is_symlink(), "Expected a regular directory")
    paths = []
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Symlinks are forbidden in recovery bundles")
        if path.is_dir():
            continue
        require(path.is_file(), "Only regular files are supported")
        paths.append(path)
    return paths


def clean_state(root):
    require((root / JOURNAL).is_file() and (root / JOBS).is_file(),
            "Default journal and ingest state must exist")
    for suffix in ("-wal", "-shm", "-journal"):
        require(not (root / (JOURNAL + suffix)).exists(), "SQLite sidecar exists")
    with closing(sqlite3.connect((root / JOURNAL).as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "Journal corruption")
        for table in ("tx", "undo"):
            count = db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]  # nosec B608: constant table names
            require(count == 0, "Unresolved journal; recover before backup")
    jobs = json.loads((root / JOBS).read_text(encoding="utf-8"))
    require(isinstance(jobs, list), "Invalid ingest state")
    for job in jobs:
        require(job.get("status") in ("succeeded", "failed") and job.get("finished_at")
                and not (job.get("recovering") and job.get("status") != "succeeded"),
                "Pending or unrecovered ingestion job")
    spool = root / "ingest-spool"
    require(not spool.exists() or not any(spool.iterdir()), "Ingest spool is not empty")


@contextmanager
def offline_lease(root):
    # Matches IndexJournal's POSIX exclusive file lease. API and other writers
    # must be stopped by the operator before this command.
    import fcntl
    require((root / LOCK).is_file() and not (root / LOCK).is_symlink(),
            "Existing journal lease required")
    with (root / LOCK).open("r+b") as lease:
        try:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Live journal owner; stop API first") from exc
        yield


class QdrantSnapshots:
    def __init__(self, url, key=None):
        self.http = httpx.Client(base_url=url.rstrip("/"), headers={"api-key": key} if key else {},
                                 timeout=httpx.Timeout(600, connect=15), trust_env=False,
                                 follow_redirects=False)

    def close(self):
        self.http.close()

    def result(self, method, path, **kwargs):
        response = self.http.request(method, path, **kwargs)
        response.raise_for_status()
        body = response.json()
        require(body.get("status") == "ok", "Qdrant operation failed")
        return body["result"]

    def topology(self):
        response = self.http.get("/")
        response.raise_for_status()
        version = response.json()["version"]
        require(self.result("GET", "/cluster")["status"] == "disabled",
                "Only standalone Qdrant is supported")
        require(not self.result("GET", "/aliases")["aliases"], "Aliases are not supported")
        names = sorted(row["name"] for row in self.result("GET", "/collections")["collections"])
        require(all(NAME.fullmatch(name) for name in names), "Unsupported collection name")
        return version, names

    def fingerprint(self, name):
        path = "/collections/" + quote(name, safe="")
        count = self.result("POST", path + "/points/count", json={"exact": True})["count"]
        sha = hashlib.sha256()
        seen = 0
        offset = None
        while True:
            args = {"limit": 128, "with_payload": True, "with_vector": False}
            if offset is not None:
                args["offset"] = offset
            result = self.result("POST", path + "/points/scroll", json=args)
            for point in result["points"]:
                row = {"id": point["id"], "payload": point.get("payload") or {}}
                sha.update(json.dumps(row, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False).encode() + b"\n")
                seen += 1
            next_offset = result["next_page_offset"]
            if next_offset is None:
                break
            require(next_offset != offset and seen <= count, "Unexpected scroll offset")
            offset = next_offset
        require(seen == count, "Collection changed during checkpoint")
        return {"count": count, "payload_sha256": sha.hexdigest()}

    def download(self, name, destination):
        base = "/collections/" + quote(name, safe="") + "/snapshots"
        snapshot = self.result("POST", base, params={"wait": "true"})["name"]
        require(isinstance(snapshot, str) and "/" not in snapshot and "\\" not in snapshot,
                "Invalid snapshot name")
        path = base + "/" + quote(snapshot, safe="")
        try:
            with self.http.stream("GET", path) as response:
                response.raise_for_status()
                write_file(destination, response.iter_bytes(CHUNK))
        finally:
            self.result("DELETE", path, params={"wait": "true"})

    def upload(self, name, path, checksum):
        with path.open("rb") as stream:
            result = self.result(
                "POST", "/collections/" + quote(name, safe="") + "/snapshots/upload",
                params={"priority": "snapshot", "wait": "true", "checksum": checksum},
                files={"snapshot": (path.name, stream, "application/octet-stream")})
        require(result is True, "Snapshot restore failed")


def publish(stage, target):
    for path in sorted((p for p in stage.rglob("*") if p.is_dir()),
                       key=lambda p: len(p.parts), reverse=True):
        sync_dir(path)
    sync_dir(stage)
    require(not target.exists() and not target.is_symlink(), "Destination already exists")
    stage.rename(target)
    sync_dir(target.parent)


def backup(source, destination, qdrant):
    source, destination = Path(source).absolute(), Path(destination).absolute()
    require(source == source.resolve() and destination == destination.resolve(),
            "Use canonical paths without symlinks")
    require(not destination.is_relative_to(source) and not source.is_relative_to(destination),
            "Backup must be outside source data")
    require(not destination.exists(), "Destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stage = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=destination.parent))
    try:
        with offline_lease(source):
            local_files = files_under(source)
            clean_state(source)
            checkpoint_started_at = datetime.now(timezone.utc).isoformat()
            version, names = qdrant.topology()
            require(bool(names), "No collections to back up")
            records = []
            for index, name in enumerate(names):
                relative = f"snapshots/{index:04d}.snapshot"
                before = qdrant.fingerprint(name)
                qdrant.download(name, stage / relative)
                require(qdrant.fingerprint(name) == before, "Collection changed during snapshot")
                records.append({"name": name, "file": relative, **before})
            require(qdrant.topology() == (version, names), "Collection topology changed")
            for path in local_files:
                if path.relative_to(source).as_posix() != LOCK:
                    copy_file(path, stage / "state" / path.relative_to(source))
            clean_state(stage / "state")
            inventory = {p.relative_to(stage).as_posix(): digest(p) for p in files_under(stage)}
            manifest = {"schema": 1, "created_at": datetime.now(timezone.utc).isoformat(),
                        "checkpoint_started_at": checkpoint_started_at,
                        "qdrant_version": version, "collections": records, "files": inventory}
            write_file(stage / "manifest.json", [json.dumps(manifest, sort_keys=True,
                                                             indent=2).encode()])
            publish(stage, destination)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify(bundle):
    root = Path(bundle).absolute()
    require(root == root.resolve(), "Use canonical bundle path")
    actual = {p.relative_to(root).as_posix(): p for p in files_under(root)}
    require("manifest.json" in actual, "Missing manifest")
    manifest = json.loads(actual.pop("manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("schema") == 1, "Unsupported manifest schema")
    inventory = manifest["files"]
    require(isinstance(inventory, dict) and set(actual) == set(inventory), "File inventory mismatch")
    records = manifest["collections"]
    require(isinstance(records, list) and bool(records), "Missing collections")
    names = [row["name"] for row in records]
    require(len(set(names)) == len(names) and all(NAME.fullmatch(n) for n in names),
            "Invalid collection names")
    snapshots = set()
    for index, row in enumerate(records):
        expected = f"snapshots/{index:04d}.snapshot"
        require(row["file"] == expected and expected in actual, "Invalid snapshot mapping")
        require(isinstance(row["count"], int) and row["count"] >= 0, "Invalid count")
        require(re.fullmatch(r"[0-9a-f]{64}", row["payload_sha256"]), "Invalid payload digest")
        snapshots.add(expected)
    for name, path in actual.items():
        require(name in snapshots or (name.startswith("state/") and name != "state/" + LOCK),
                "Unexpected bundle file")
        require(digest(path) == inventory[name], "Checksum or size mismatch: " + name)
    clean_state(root / "state")
    return manifest


def restore(bundle, destination, qdrant):
    bundle, destination = Path(bundle).absolute(), Path(destination).absolute()
    require(destination == destination.resolve() and not destination.exists(), "New destination required")
    require(not destination.is_relative_to(bundle) and not bundle.is_relative_to(destination),
            "Destination must be outside bundle")
    manifest = verify(bundle)  # verify ALL files before remote mutations
    version, names = qdrant.topology()
    require(not names, "Restore target Qdrant must be empty")
    require(version == manifest["qdrant_version"], "Restore requires matching Qdrant version")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stage = Path(tempfile.mkdtemp(prefix=".restore-", dir=destination.parent))
    try:
        for row in manifest["collections"]:
            name = row["name"]
            require(name not in qdrant.topology()[1], "Restore target changed")
            qdrant.upload(name, bundle / row["file"], manifest["files"][row["file"]]["sha256"])
            require(qdrant.fingerprint(name) == {key: row[key] for key in ("count", "payload_sha256")},
                    "Restored collection verification failed")
        require(qdrant.topology() == (version, sorted(row["name"] for row in manifest["collections"])),
                "Restored topology mismatch")
        for path in files_under(bundle / "state"):
            copy_file(path, stage / path.relative_to(bundle / "state"))
        clean_state(stage)
        publish(stage, destination)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)
