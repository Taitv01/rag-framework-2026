"""Synthetic protocol/coverage benchmark with a fake generator, not LLM quality."""
import argparse
import json
from pathlib import Path
import time

from src.books.abstractive import generate_candidates
from src.core.book_intelligence import BookChapter, verify_excerpt


def count(text):
    return len(text.encode("utf-8"))


def fake(request, cap):
    data = json.loads(request)["source_data"]
    last = data["sentences"][-1]
    return json.dumps({"claims": [{"text": "Đoạn này đề cập một luận điểm.",
                                  "evidence": [last["id"]]}]}, ensure_ascii=False)


def run():
    cases = []
    for size in (2, 1000):
        chapters = [BookChapter(str(i), f"Chương {i}",
                                "Dữ liệu tiếng Việt có dấu. " * size + "Kết luận cuối chương.")
                    for i in range(12 if size == 1000 else 1)]
        start = time.perf_counter()
        report = generate_candidates(chapters, fake, count, generator_id="synthetic-protocol-v1")
        elapsed = (time.perf_counter()-start)*1000
        source = {c.key: c for c in chapters}
        positions = {c.key: 0 for c in chapters}
        citations = 0
        for row in report["windows"]:
            key = row["chapter_key"]
            if row["start"] != positions[key]:
                raise ValueError("Noncontiguous dispatch")
            positions[key] = row["end"]
            for claim in row["claims"]:
                if claim.status != "unverified_semantics" or not all(
                    verify_excerpt(e, source[key]) and row["start"] <= e.start < e.end <= row["end"]
                    for e in claim.evidence
                ):
                    raise ValueError("Invalid claim provenance")
                citations += len(claim.evidence)
        if (not report["complete"] or report["semantic_verified"]
                or report["sentences_scanned"] != len(chapters)*(size+1)
                or any(positions[c.key] != len(c.text) for c in chapters)
                or report["input_units"]+report["output_units"] > report["reserved_units"]):
            raise ValueError("Incomplete candidate protocol")
        cases.append({k: report[k] for k in ("chapter_count", "characters_scanned", "sentences_scanned",
                                            "window_count", "claim_count", "input_units",
                                            "output_units", "reserved_units")})
        cases[-1].update(verified_reference_locations=citations, elapsed_ms=elapsed)
    return {"scope": "synthetic_fake_generator_protocol_only", "passed": True,
            "real_model": False, "semantic_verified": False, "cases": cases}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
