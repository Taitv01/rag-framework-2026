"""Conservative backup vault monitoring and retention planning. Never deletes files.

One dedicated vault per corpus and key generation. Verify every envelope using
the authenticated manifest, not filenames, file mtime or an unauthenticated
sidecar. A corrupt, unknown, stale or insufficient vault is not healthy.
"""
import hashlib
import json
import math
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

from src.core.disaster_recovery import require
from src.core.encrypted_backup import canonical, disjoint, verify_encrypted


def utc_time(value):
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None and stamp.utcoffset() is not None,
            "Timezone required")
    return stamp.astimezone(timezone.utc)


def private_vault(vault, staging):
    vault, staging = map(canonical, (vault, staging))
    disjoint(vault, staging)
    info = vault.stat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and not info.st_mode & 0o077, "Vault must be an owner-only directory")
    return vault, staging


def manifest_id(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def inspect_vault(vault, key, staging, *, max_age_hours=24, keep_min=3,
                  keep_days=30, now=None):
    """Return a read-only report. 'review' is never a deletion authorization."""
    require(math.isfinite(max_age_hours) and max_age_hours > 0, "Invalid RPO target")
    require(isinstance(keep_min, int) and keep_min >= 2, "Keep at least two checkpoints")
    require(isinstance(keep_days, int) and keep_days >= 1, "Invalid retention days")
    vault, staging = private_vault(vault, staging)
    now = now or datetime.now(timezone.utc)
    require(now.tzinfo is not None and now.utcoffset() is not None, "Timezone required")
    now = now.astimezone(timezone.utc)
    records, problems = [], []
    # Dedicated vault: unexpected entries fail closed instead of being ignored.
    # Operator must ensure exclusive access while monitoring.
    for path in sorted(vault.iterdir()):
        if not path.name.endswith(".enc") or path.is_symlink() or not path.is_file():
            problems.append({"name": path.name, "error": "unexpected_entry"})
            continue
        try:
            manifest = verify_encrypted(path, key, staging)
            completed = utc_time(manifest["created_at"])
            # Legacy bundles lack a conservative checkpoint-start timestamp.
            started = utc_time(manifest.get("checkpoint_started_at", manifest["created_at"]))
            require(started <= completed <= now, "Invalid checkpoint timestamp")
            records.append({"name": path.name, "checkpoint_id": manifest_id(manifest),
                            "checkpoint_at": started.isoformat(),
                            "completed_at": completed.isoformat(),
                            "legacy_timestamp": "checkpoint_started_at" not in manifest,
                            "age_hours": (now - started).total_seconds() / 3600,
                            "bytes": path.stat().st_size,
                            "collections": len(manifest["collections"])})
        except Exception as exc:
            problems.append({"name": path.name, "error": type(exc).__name__})
    records.sort(key=lambda row: (row["checkpoint_at"], row["name"]), reverse=True)
    unique = list(dict.fromkeys(row["checkpoint_id"] for row in records))
    latest = records[0] if records else None
    if not latest:
        health = "no_verified_backup"
    elif problems:
        health = "verification_failed"
    elif latest["legacy_timestamp"]:
        health = "checkpoint_start_unknown"
    elif latest["age_hours"] > max_age_hours:
        health = "stale"
    elif len(unique) < keep_min:
        health = "insufficient_distinct_checkpoints"
    else:
        health = "healthy"
    # Keep ALL files for the newest distinct checkpoints, all recent files and
    # all legacy timestamps. Any unhealthy result blocks retention suggestions.
    protected = set(unique[:keep_min])
    for row in records:
        if health != "healthy":
            row["retention"] = "hold"
        elif row["checkpoint_id"] in protected or row["legacy_timestamp"] or (
                row["age_hours"] <= keep_days * 24):
            row["retention"] = "keep"
        else:
            row["retention"] = "review"
    return {"schema": 1, "checked_at": now.isoformat(), "health": health,
            "verified_files": len(records), "distinct_checkpoints": len(unique),
            "latest_checkpoint_age_hours": round(latest["age_hours"], 6) if latest else None,
            "checkpoint_age_basis": ("completion_only" if latest and latest["legacy_timestamp"]
                                     else "checkpoint_start" if latest else None),
            "max_age_hours": max_age_hours, "keep_min": keep_min, "keep_days": keep_days,
            "retention_mode": "advisory_only_no_deletion",
            "records": records, "problems": problems}
