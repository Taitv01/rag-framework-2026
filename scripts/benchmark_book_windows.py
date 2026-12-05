"""Deterministic full-source window accounting, not semantic quality."""
import argparse
import json
from pathlib import Path
import time

from src.books.windowed_summary import reduce_windows, summarize_windows
from src.core.book_intelligence import BookChapter, verify_excerpt


def run():
    rows = []
    for size in (2, 1000):
        chapters = [BookChapter(str(i), f"Chương {i}",
                                ("Dữ liệu tiếng Việt có dấu. " * size) + "Kết luận cuối chương.")
                    for i in range(12 if size == 1000 else 1)]
        start = time.perf_counter()
        result = summarize_windows(chapters, lambda text: len(text.encode("utf-8")),
                                   max_units=4096, max_sentences=128)
        elapsed = (time.perf_counter() - start) * 1000
        citations = 0
        by_chapter = {chapter.key: [] for chapter in chapters}
        for w in result["windows"]:
            by_chapter[w.chapter_key].append(w)
        for chapter in chapters:
            previous = 0
            for w in by_chapter[chapter.key]:
                if (w.start != previous or w.input_units > 4096 or w.sentence_count > 128
                        or w.input_units != len(chapter.text[w.start:w.end].encode("utf-8"))
                        or not all(verify_excerpt(e, chapter) and w.start <= e.start < e.end <= w.end
                                   for e in w.outline)):
                    raise ValueError("Window coverage or provenance failed")
                previous = w.end
                citations += len(w.outline)
            if previous != len(chapter.text):
                raise ValueError("Incomplete chapter")
        expected = sum(len(chapter.text) for chapter in chapters)
        if result["characters_scanned"] != expected or result["sentences_scanned"] != len(chapters) * (size + 1):
            raise ValueError("Incomplete source accounting")
        reduced = reduce_windows(chapters, result, lambda text: len(text.encode("utf-8")),
                                 max_units=4096, max_sentences=128)
        if len(reduced["chapters"]) != len(chapters):
            raise ValueError("Incomplete reduction")
        overview_citations = 0
        for chapter, row in zip(chapters, reduced["chapters"]):
            if row["key"] != chapter.key or not all(verify_excerpt(e, chapter) for e in row["outline"]):
                raise ValueError("Invalid reduction provenance")
            overview_citations += len(row["outline"])
        rows.append({"overview_citations": overview_citations,
                     "chapters": len(chapters), "characters": expected,
                     "sentences": result["sentences_scanned"], "windows": result["window_count"],
                     "verified_citations": citations, "latency_ms": elapsed})
    return {"scope": "synthetic_window_coverage_utf8_byte_budget", "passed": True, "cases": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
