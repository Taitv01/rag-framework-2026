"""Real local semantic hierarchy vs equal-budget lexical baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

from src.core.book_intelligence import BookChapter, analyze_book, verify_excerpt
from src.core.hierarchical_book_summary import summarize_hierarchy
from src.core.book_model_assets import staged_book_model
from src.core.book_semantic_scorer import BookSemanticScorer
from src.core.pinned_model_manifests import pinned_manifest
from src.core.semantic_evidence_adapter import MODEL, REVISION

FIXTURE = Path("evals/book_semantic_v2/books.json")


def run(report):
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Real model benchmark is CI-only")
    import torch
    from huggingface_hub import snapshot_download

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = FIXTURE.read_bytes()
    report["fixture_sha256"] = hashlib.sha256(data).hexdigest()
    books = json.loads(data)
    if len(books) != 3 or any(len(book["chapters"]) != 4 for book in books):
        raise ValueError("Incomplete authored fixture")
    start = time.perf_counter()
    with staged_book_model(snapshot_download, MODEL, REVISION, pinned_manifest("reranker")) as model_path:
        _benchmark(report, books, model_path, start)


def _benchmark(report, books, model_path, start):
    dev = [json.loads(line) for line in Path("evals/evidence_calibration/dev.jsonl")
           .read_text(encoding="utf-8").splitlines() if line.strip()]
    scorer = BookSemanticScorer(model_path, dev)
    report["asset_manifest"] = scorer.adapter.asset_manifest
    report["init_seconds"] = time.perf_counter()-start
    lexical_hits = semantic_hits = overview_hits = 0
    for book in books:
        chapters = [BookChapter(row["key"], row["title"], row["text"]) for row in book["chapters"]]
        baseline = analyze_book(chapters, sections_per_chapter=2)
        start = time.perf_counter()
        semantic = summarize_hierarchy(chapters, book["title"], scorer, sections_per_chapter=2)
        elapsed = (time.perf_counter()-start)*1000
        rows = []
        for chapter, gold_row, old, new, overview in zip(
                chapters, book["chapters"], baseline["chapters"], semantic["chapters"], semantic["overview"]):
            gold = gold_row["gold"]
            if len(gold) != 2 or len(set(gold)) != 2 or any(text not in chapter.text for text in gold):
                raise ValueError("Invalid gold fixture")
            if (len(old["outline"]) != 2 or len(new["sections"]) != 2
                    or new["key"] != chapter.key or overview not in new["sections"]
                    or not all(verify_excerpt(e, chapter) for e in (*old["outline"], *new["sections"], overview))):
                raise ValueError("Invalid provenance")
            old_hits = sum(e.text == expected for e, expected in zip(old["outline"], gold))
            new_hits = sum(e.text == expected for e, expected in zip(new["sections"], gold))
            main_hit = overview.text in gold
            lexical_hits += old_hits
            semantic_hits += new_hits
            overview_hits += main_hit
            rows.append({"chapter": chapter.key, "lexical_hits": old_hits,
                         "semantic_hits": new_hits, "overview_hit": main_hit,
                         "selected_offsets": [e.start for e in new["sections"]]})
        if semantic["sentences_scanned"] != 24 or semantic["scored_pairs"] != 32:
            raise ValueError("Incomplete scoring coverage")
        report["books"].append({"id": book["id"], "rows": rows, "latency_ms": elapsed,
                                "input_tokens": semantic["input_tokens"], "pairs": semantic["scored_pairs"]})
    report.update(lexical_hits=lexical_hits, semantic_hits=semantic_hits, overview_hits=overview_hits,
                  section_total=24, overview_total=12, complete=True,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    report["acceptance_checks"] = {
        "semantic_hits_at_least_18": {"actual": semantic_hits, "required": 18, "passed": semantic_hits >= 18},
        "semantic_not_worse_than_lexical": {"semantic": semantic_hits, "lexical": lexical_hits, "passed": semantic_hits >= lexical_hits},
        "overview_hits_at_least_9": {"actual": overview_hits, "required": 9, "passed": overview_hits >= 9},
    }
    report["passed"] = all(check["passed"] for check in report["acceptance_checks"].values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"scope": "authored_book_semantic_extractive", "model": MODEL,
              "revision": REVISION, "complete": False, "passed": False, "books": []}
    try:
        run(report)
    finally:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
