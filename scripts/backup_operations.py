"""One-shot verified backup or read-only vault monitoring for a maintenance host."""
import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from time import monotonic

from src.core.backup_operations import inspect_vault, private_vault, manifest_id
from src.core.disaster_recovery import QdrantSnapshots, require
from src.core.encrypted_backup import backup_encrypted, read_key, verify_encrypted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "monitor"))
    parser.add_argument("--vault", required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--staging", required=True)
    parser.add_argument("--data")
    parser.add_argument("--url", default=os.getenv("QDRANT_URL"))
    parser.add_argument("--offline-confirmed", action="store_true")
    parser.add_argument("--max-age-hours", type=float, default=24)
    parser.add_argument("--keep-min", type=int, default=3)
    parser.add_argument("--keep-days", type=int, default=30)
    args = parser.parse_args()
    qdrant = None
    started = monotonic()
    try:
        vault, staging = private_vault(args.vault, args.staging)
        key = read_key(args.key_file)
        if args.action == "monitor":
            report = inspect_vault(vault, key, staging, max_age_hours=args.max_age_hours,
                                   keep_min=args.keep_min, keep_days=args.keep_days)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if report["health"] == "healthy" else 1
        if not (args.offline_confirmed and args.url and args.data):
            parser.error("backup requires offline confirmation, URL and data path")
        qdrant = QdrantSnapshots(args.url, os.getenv("QDRANT_API_KEY"))
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = vault / f"checkpoint-{timestamp}-{uuid.uuid4().hex}.enc"
        manifest = backup_encrypted(args.data, output, qdrant, key, staging)
        verified = verify_encrypted(output, key, staging)
        require(manifest_id(verified) == manifest_id(manifest), "Backup verification mismatch")
        print(json.dumps({"schema": 1, "status": "verified", "name": output.name,
                          "checkpoint_at": manifest["checkpoint_started_at"],
                          "bytes": output.stat().st_size,
                          "elapsed_seconds": round(monotonic() - started, 3)}))
        return 0
    except Exception as exc:
        print(json.dumps({"schema": 1, "status": "failed", "error": type(exc).__name__}),
              file=sys.stderr)
        return 1
    finally:
        if qdrant is not None:
            qdrant.close()


if __name__ == "__main__":
    sys.exit(main())
