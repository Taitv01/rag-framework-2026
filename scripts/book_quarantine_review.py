"""Local-only quarantine review CLI; do not publish the source or appendix."""
import argparse
from pathlib import Path

from scripts.book_claim_review import _list, _record, read_json, write_private
from src.books.quarantine_review import prepare_quarantine_review, review_quarantined_source
from src.core.book_intelligence import BookChapter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    review = commands.add_parser("review")
    for command in (prepare, review):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    review.add_argument("--review-a", type=Path, required=True)
    review.add_argument("--review-b", type=Path, required=True)
    args = parser.parse_args(argv)
    source = _record(read_json(args.input), ("work", "chapters"))
    chapters = [BookChapter(**_record(c, ("key", "title", "text")))
                for c in _list(source["chapters"], 16)]
    if args.command == "prepare":
        result = prepare_quarantine_review(chapters, source["work"])
    else:
        result = review_quarantined_source(chapters, source["work"],
                                           [read_json(args.review_a), read_json(args.review_b)])
    write_private(args.out, result)
    print("Private quarantine review output written locally; do not feed it to a model.")


if __name__ == "__main__":
    main()
