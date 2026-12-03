"""Synthetic checkpoint interruption/resume parity, not LLM quality."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from src.books.checkpoint import process_book
from src.books.windowed_summary import reduce_windows, summarize_windows
from src.core.book_intelligence import BookChapter, verify_excerpt


def count(text):
    return len(text.encode("utf-8"))


def run():
    chapters = [BookChapter(str(i), f"Chương {i}",
                            "Dữ liệu tiếng Việt có dấu. " * 1000 + "Kết luận cuối chương.")
                for i in range(12)]
    expected = reduce_windows(chapters, summarize_windows(chapters, count), count)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "job.sqlite"
        start = time.perf_counter()
        paused = process_book(path, chapters, count, counter_id="utf8-v1", step_limit=6)
        pause_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        result = process_book(path, chapters, count, counter_id="utf8-v1")
        resume_ms = (time.perf_counter()-start)*1000
        again = process_book(path, chapters, count, counter_id="utf8-v1")
        if (paused["complete"] or paused["result"] is not None or paused["completed_chapters"] != 6
                or not result["complete"] or result["new_chapters"] != 6 or result["reused_chapters"] != 6
                or result["result"] != expected or again["result"] != expected
                or again["new_chapters"] != 0):
            raise ValueError("Checkpoint parity or resume failed")
        citations = [e for row in result["result"]["chapters"] for e in row["outline"]]
        source = {c.key: c for c in chapters}
        if not citations or not all(verify_excerpt(e, source[e.chapter_key]) for e in citations):
            raise ValueError("Invalid resumed citations")
        return {"scope": "synthetic_local_checkpoint_utf8_units", "passed": True,
                "chapters": len(chapters), "sentences": expected["sentences_scanned"],
                "windows": expected["window_count"], "reused_chapters": result["reused_chapters"],
                "recomputed_chapters": result["new_chapters"], "verified_citations": len(citations),
                "pause_ms": pause_ms, "resume_ms": resume_ms, "db_bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
