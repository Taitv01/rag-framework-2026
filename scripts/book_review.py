"""Local operator CLI. Do not upload source bundles or private labels to CI."""
import argparse
import json
from pathlib import Path

from src.books.review_protocol import evaluate_review, prepare_review
from src.core.book_intelligence import BookChapter


def read_json(path):
    with path.open("rb") as f:
        data = f.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError("Review input exceeds byte budget")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    score = sub.add_parser("score")
    for p in (prepare, score):
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    score.add_argument("--review-a", type=Path, required=True)
    score.add_argument("--review-b", type=Path, required=True)
    args = parser.parse_args()
    source = read_json(args.source)
    chapters = [BookChapter(**row) for row in source["chapters"]]
    result = (prepare_review(chapters, source["work"]) if args.command == "prepare"
              else evaluate_review(chapters, source["work"],
                                   [read_json(args.review_a), read_json(args.review_b)]))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print("Review output written locally (no source text printed).")


if __name__ == "__main__":
    main()
