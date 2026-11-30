"""Operator CLI; run offline against a dedicated single-node Qdrant."""
import argparse
import json
import os
import sys

from src.core.disaster_recovery import QdrantSnapshots, backup, restore, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backup", "verify", "restore"))
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--data")
    parser.add_argument("--url", default=os.getenv("QDRANT_URL"))
    parser.add_argument("--offline-confirmed", action="store_true",
                        help="API stopped, exclusive Qdrant access, restore target disposable")
    args = parser.parse_args()
    qdrant = None
    try:
        if args.action == "verify":
            manifest = verify(args.bundle)
        else:
            if not (args.offline_confirmed and args.url and args.data):
                parser.error("backup/restore require --offline-confirmed, --url and --data")
            qdrant = QdrantSnapshots(args.url, os.getenv("QDRANT_API_KEY"))
            operation = backup if args.action == "backup" else restore
            if args.action == "backup":
                manifest = operation(args.data, args.bundle, qdrant)
            else:
                manifest = operation(args.bundle, args.data, qdrant)
        print(json.dumps({"action": args.action, "collections": len(manifest["collections"]),
                          "files": len(manifest["files"])}, indent=2))
    except Exception as exc:
        # URLs, provider response bodies and credentials are never printed.
        print(f"Recovery operation failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        if qdrant is not None:
            qdrant.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
