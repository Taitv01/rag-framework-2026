"""Synthetic registry scale and exact duplicate accounting."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from src.books.identity import BookRegistry, Edition, Work


def run():
    with TemporaryDirectory() as directory:
        registry = BookRegistry(Path(directory) / "books.sqlite", "synthetic")
        start = time.perf_counter()
        for i in range(1000):
            work = Work(f"w{i//2:04d}", f"Tác phẩm {i//2}", ("Tác giả",))
            edition = Edition(f"e{i:04d}", work.work_id, work.title, "vi" if i % 2 == 0 else "en")
            row = registry.register(work, edition, f"source-{i//2}".encode(), format="text")
            if not row["asset_added"] or row["exact_byte_matches"] != i % 2 + 1:
                raise ValueError("Unexpected duplicate accounting")
        elapsed = (time.perf_counter()-start)*1000
        verified = sum(len(registry.editions(f"w{i:04d}")) for i in range(500))
        if verified != 1000:
            raise ValueError("Incomplete edition coverage")
        return {"scope": "synthetic_local_book_registry", "passed": True, "works": 500,
                "editions": verified, "unique_byte_sources": 500, "registration_ms": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
