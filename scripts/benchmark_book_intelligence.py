"""Authored book extraction and long-source structural benchmark (no LLM)."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import time

from src.core.book_intelligence import BookChapter, analyze_book, verify_excerpt

FIXTURE = Path("evals/book_intelligence_v1/books.json")


def run():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Run synthetic acceptance in GitHub Actions")
    data = FIXTURE.read_bytes()
    books = json.loads(data)
    if len(books) != 2 or sum(len(book["chapters"]) for book in books) != 6:
        raise ValueError("Unexpected authored corpus coverage")
    report = {"scope": "authored_extractive_book_and_long_source", "passed": False,
              "fixture_sha256": hashlib.sha256(data).hexdigest(), "books": []}
    errors = []
    for book in books:
        chapters = [BookChapter(row["key"], row["title"], row["text"]) for row in book["chapters"]]
        by_key = {chapter.key: chapter for chapter in chapters}
        start = time.perf_counter()
        result = analyze_book(chapters, book["topics"])
        elapsed = (time.perf_counter() - start) * 1000
        excerpts = [excerpt for row in result["chapters"] for excerpt in row["outline"]]
        excerpts += [excerpt for row in result["topics"] for excerpt in row["evidence"]]
        valid = all(verify_excerpt(excerpt, by_key[excerpt.chapter_key]) for excerpt in excerpts)
        expected = {topic: {row["key"] for row in book["chapters"] if topic in row["expected"]}
                    for topic in book["topics"]}
        actual = {row["topic"]: {excerpt.chapter_key for excerpt in row["evidence"]}
                  for row in result["topics"]}
        if (not valid or expected != actual or result["chapter_count"] != 3
                or result["characters_scanned"] != sum(len(c.text) for c in chapters)
                or any(len(row["outline"]) != 4 for row in result["chapters"])):
            errors.append(book["book"])
        report["books"].append({"book": book["book"], "chapter_count": result["chapter_count"],
                                "sentences": result["sentences_scanned"], "latency_ms": elapsed,
                                "verified_excerpts": len(excerpts) if valid else 0,
                                "topic_membership_exact": actual == expected,
                                "topics": [{"topic": row["topic"], "matching_chapters": row["matching_chapters"],
                                            "evidence": [asdict(e) for e in row["evidence"]]}
                                           for row in result["topics"]]})
    chapters = [BookChapter(str(i), "Hồ sơ vận hành",
                            ("Nhóm ghi chép dữ liệu và kiểm tra tình trạng thiết bị. " * 1000)
                            + "Kết luận cuối cùng: bảo toàn tài liệu.")
                for i in range(12)]
    start = time.perf_counter()
    large = analyze_book(chapters, ["bảo toàn tài liệu", "không có chủ đề"])
    elapsed = (time.perf_counter() - start) * 1000
    by_key = {chapter.key: chapter for chapter in chapters}
    late = large["topics"][0]
    citations = [excerpt for row in large["chapters"] for excerpt in row["outline"]] + list(late["evidence"])
    if (large["chapter_count"] != 12 or large["sentences_scanned"] != 12012
            or large["characters_scanned"] != sum(len(c.text) for c in chapters)
            or len(late["evidence"]) != 12 or late["omitted_chapters"]
            or large["topics"][1]["matching_chapters"]
            or any(e.start <= 20_000 for e in late["evidence"])
            or not all(verify_excerpt(e, by_key[e.chapter_key]) for e in citations)
            or large != analyze_book(chapters, ["bảo toàn tài liệu", "không có chủ đề"])):
        errors.append("long_source")
    report["long_source"] = {"chapters": large["chapter_count"], "characters": large["characters_scanned"],
                             "sentences": large["sentences_scanned"], "latency_ms": elapsed,
                             "late_topic_matches": len(late["evidence"]), "citations": len(citations)}
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    report["errors"] = errors
    report["passed"] = not errors
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
