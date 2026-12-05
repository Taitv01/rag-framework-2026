"""Offline encrypted backup CLI. Never pass raw keys on the command line."""
import argparse
import json
import os
import sys
from time import monotonic

from src.core.disaster_recovery import QdrantSnapshots
from src.core.encrypted_backup import (
    backup_encrypted, read_key, restore_encrypted, seal, unseal, verify_encrypted,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "verify", "restore", "seal", "unseal"))
    parser.add_argument("--envelope", required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--staging", required=True)
    parser.add_argument("--data")
    parser.add_argument("--bundle")
    parser.add_argument("--url", default=os.getenv("QDRANT_URL"))
    parser.add_argument("--offline-confirmed", action="store_true")
    args = parser.parse_args()
    qdrant = None
    started = monotonic()
    try:
        key = read_key(args.key_file)
        if args.action in ("backup", "restore"):
            if not (args.offline_confirmed and args.url and args.data):
                parser.error("backup/restore need offline confirmation, URL and data path")
            qdrant = QdrantSnapshots(args.url, os.getenv("QDRANT_API_KEY"))
            if args.action == "backup":
                manifest = backup_encrypted(args.data, args.envelope, qdrant, key, args.staging)
            else:
                manifest = restore_encrypted(args.envelope, args.data, qdrant, key, args.staging)
        elif args.action == "verify":
            manifest = verify_encrypted(args.envelope, key, args.staging)
        else:
            if not args.bundle:
                parser.error("seal/unseal need --bundle")
            if args.action == "seal":
                manifest = seal(args.bundle, args.envelope, key, args.staging)
            else:
                manifest = unseal(args.envelope, args.bundle, key, args.staging)
        print(json.dumps({"action": args.action, "collections": len(manifest["collections"]),
                          "files": len(manifest["files"]),
                          "checkpoint_created_at": manifest["created_at"],
                          "elapsed_seconds": round(monotonic() - started, 3)}, indent=2))
        return 0
    except Exception as exc:
        print(f"Encrypted recovery failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        if qdrant:
            qdrant.close()


if __name__ == "__main__":
    sys.exit(main())
