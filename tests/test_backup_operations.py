from datetime import datetime, timedelta, timezone
import json
import os
import shutil

import pytest

from src.core.backup_operations import inspect_vault
from src.core.disaster_recovery import backup
from src.core.encrypted_backup import seal
from tests.recovery_helpers import FakeQdrant, state

NOW = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)


def make_vault(tmp_path):
    source, vault, staging = [tmp_path / x for x in ("data", "vault", "staging")]
    state(source)
    vault.mkdir(mode=0o700)
    staging.mkdir(mode=0o700)
    return source, vault, staging, os.urandom(32)


def checkpoint(tmp_path, source, vault, staging, key, name, age, legacy=False):
    bundle = tmp_path / ("bundle-" + name)
    backup(source, bundle, FakeQdrant(["main"]))
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    start = NOW - timedelta(hours=age)
    manifest["created_at"] = start.isoformat()
    if legacy:
        manifest.pop("checkpoint_started_at", None)
    else:
        manifest["checkpoint_started_at"] = start.isoformat()
    path.write_text(json.dumps(manifest))
    dest = vault / (name + ".enc")
    seal(bundle, dest, key, staging)
    return dest


def test_retention_is_read_only_and_uses_authenticated_time(tmp_path):
    source, vault, staging, key = make_vault(tmp_path)
    for name, age in [("old", 1000), ("second", 800), ("latest", 1)]:
        checkpoint(tmp_path, source, vault, staging, key, name, age)
    before = {p.name: p.read_bytes() for p in vault.iterdir()}
    report = inspect_vault(vault, key, staging, now=NOW, keep_min=2, keep_days=30)
    assert report["health"] == "healthy"
    assert report["latest_checkpoint_age_hours"] == 1
    assert {r["name"]: r["retention"] for r in report["records"]} == {
        "latest.enc": "keep", "second.enc": "keep", "old.enc": "review"}
    assert {p.name: p.read_bytes() for p in vault.iterdir()} == before


def test_duplicate_copies_do_not_satisfy_minimum(tmp_path):
    source, vault, staging, key = make_vault(tmp_path)
    latest = checkpoint(tmp_path, source, vault, staging, key, "latest", 1)
    shutil.copyfile(latest, vault / "duplicate.enc")
    report = inspect_vault(vault, key, staging, now=NOW, keep_min=2)
    assert report["verified_files"] == 2
    assert report["distinct_checkpoints"] == 1
    assert report["health"] == "insufficient_distinct_checkpoints"
    assert all(row["retention"] == "hold" for row in report["records"])


@pytest.mark.parametrize("fault,expected", [
    ("corrupt", "verification_failed"), ("unexpected", "verification_failed"),
    ("future", "verification_failed"), ("stale", "stale"),
    ("legacy", "checkpoint_start_unknown"),
])
def test_unhealthy_vault_holds_everything(tmp_path, fault, expected):
    source, vault, staging, key = make_vault(tmp_path)
    checkpoint(tmp_path, source, vault, staging, key, "old", 1000)
    checkpoint(tmp_path, source, vault, staging, key, "latest",
               50 if fault == "stale" else -1 if fault == "future" else 1,
               legacy=fault == "legacy")
    if fault == "corrupt":
        (vault / "bad.enc").write_bytes(b"bad")
    elif fault == "unexpected":
        (vault / "unexpected.txt").write_text("unexpected")
    report = inspect_vault(vault, key, staging, now=NOW, keep_min=2)
    assert report["health"] == expected
    assert all(row["retention"] == "hold" for row in report["records"])


def test_empty_vault_and_invalid_policy(tmp_path):
    _, vault, staging, key = make_vault(tmp_path)
    report = inspect_vault(vault, key, staging, now=NOW)
    assert report["health"] == "no_verified_backup"
    with pytest.raises(ValueError):
        inspect_vault(vault, key, staging, now=NOW, keep_min=1)
    with pytest.raises(ValueError):
        inspect_vault(vault, key, staging, now=NOW, max_age_hours=float("nan"))
