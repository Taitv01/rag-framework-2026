"""Local semantic review handoff; never upload private source or labels to CI."""
import argparse
import json
import os
from pathlib import Path

from src.books.abstractive import CandidateClaim
from src.books.claim_review_protocol import assemble_reviewed_candidates, evaluate_claim_review, prepare_claim_review, evaluate_reviewed_coverage
from src.books.synthesis import PROFILES
from src.core.book_intelligence import BookChapter, Excerpt

MAX_INPUT_BYTES = 32_000_000


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("Invalid JSON constant")


def read_json(path):
    with path.open("rb") as handle:
        data = handle.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("Review input exceeds byte budget")
    return json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid_constant)


def _record(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("Invalid review input record")
    return value


def _list(value, cap):
    if not isinstance(value, list) or not 1 <= len(value) <= cap:
        raise ValueError("Invalid review input list")
    return value


def load_input(source):
    """Decode JSON representations of immutable claim and excerpt dataclasses.

    Never trust serialized source positions or semantic status. The review
    protocol revalidates complete source coverage after reconstruction.
    """
    _record(source, ("work", "chapters", "report"))
    chapters = [BookChapter(**_record(c, ("key", "title", "text")))
                for c in _list(source["chapters"], 128)]
    report = source["report"]
    if not isinstance(report, dict):
        raise ValueError("Invalid candidate report")
    rows = []
    for window in _list(report.get("windows"), 4096):
        _record(window, ("chapter_key", "chapter_sha256", "start", "end", "sentence_count", "claims"))
        claims = []
        for claim in _list(window["claims"], 8):
            _record(claim, ("text", "evidence", "status"))
            evidence = tuple(Excerpt(**_record(e, ("chapter_key", "chapter_sha256", "start", "end", "text")))
                             for e in _list(claim["evidence"], 8))
            claims.append(CandidateClaim(claim["text"], evidence, claim["status"]))
        rows.append({**window, "claims": tuple(claims)})
    return chapters, {**report, "windows": tuple(rows)}, source["work"]


def write_private(path, result):
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("Review output exceeds byte budget")
    # Trusted operator directory. Exclusive creation avoids overwriting labels or sources.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    score = sub.add_parser("score")
    assemble = sub.add_parser("assemble")
    coverage = sub.add_parser("coverage")
    salience = sub.add_parser("prepare-salience")
    for command in (prepare, score, assemble, coverage, salience):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    for command in (score, assemble, coverage):
        command.add_argument("--review-a", type=Path, required=True)
        command.add_argument("--review-b", type=Path, required=True)
    for command in (assemble, coverage):
        command.add_argument("--profile", choices=tuple(PROFILES), default="standard")
    coverage.add_argument("--salience-a", type=Path, required=True)
    coverage.add_argument("--salience-b", type=Path, required=True)
    args = parser.parse_args(argv)
    chapters, report, work = load_input(read_json(args.input))
    if args.command == "prepare":
        result = prepare_claim_review(chapters, report, work)
    elif args.command == "prepare-salience":
        from src.books.review_protocol import prepare_review
        result = prepare_review(chapters, work)
    else:
        reviews = [read_json(args.review_a), read_json(args.review_b)]
        if args.command == "score":
            result = evaluate_claim_review(chapters, report, work, reviews)
        elif args.command == "assemble":
            result = assemble_reviewed_candidates(chapters, report, work, reviews, profile=args.profile)
        else:
            result = evaluate_reviewed_coverage(chapters, report, work, reviews,
                                                [read_json(args.salience_a), read_json(args.salience_b)],
                                                profile=args.profile)
    write_private(args.out, result)
    print("Claim review output written locally (no source text printed).")


if __name__ == "__main__":
    main()
