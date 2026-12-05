"""Synthetic catalog revision and original-text citation verification."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from src.books.citations import resolve_citations
from src.books.identity import BookRegistry, Edition, Work
from src.books.structure import parse_markdown
from src.core.book_intelligence import analyze_book
from src.core.knowledge_catalog import KnowledgeCatalog


def run():
    source = "\n".join(f"## Chương {i}\n" + "Dữ liệu tiếng Việt. " * 1000 + "Kết luận chương."
                       for i in range(1, 13))
    data = source.encode("utf-8")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        registry = BookRegistry(root / "books.sqlite", "synthetic")
        catalog = KnowledgeCatalog(root / "catalog")
        asset = registry.register(Work("work", "Sách", ("Tác giả",)),
                                  Edition("edition", "work", "Sách", "vi"), data, format="markdown")
        catalog.put("book", data)
        catalog.put("book", b"new revision")
        chapters = [s.chapter for s in parse_markdown(source, "Sách").chapters]
        excerpts = [e for row in analyze_book(chapters, sections_per_chapter=8)["chapters"]
                    for e in row["outline"]]
        start = time.perf_counter()
        result = resolve_citations(registry, catalog, edition_id="edition", source_sha256=asset["sha256"],
                                   format="markdown", logical_key="book", revision=1, excerpts=excerpts)
        elapsed = (time.perf_counter()-start)*1000
        for row in result["citations"]:
            segment = row["segments"][0]
            if source[segment["source_start"]:segment["source_end"]] != row["text"]:
                raise ValueError("Citation coordinate mismatch")
        if len(result["citations"]) != 96 or result["semantic_verified"]:
            raise ValueError("Incomplete or overstated citation report")
        return {"scope": "synthetic_edition_citation_resolution", "passed": True,
                "chapters": len(chapters), "characters": len(source), "citations": 96,
                "historical_revision": 1, "elapsed_ms": elapsed, "semantic_verified": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
