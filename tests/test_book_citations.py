from dataclasses import replace
from io import BytesIO

import pytest

from src.books.citations import resolve_citations
from src.books.formats import parse_epub, parse_pdf
from src.books.identity import BookRegistry, Edition, Work
from src.books.structure import parse_markdown
from src.core.book_intelligence import Excerpt, analyze_book, digest
from src.core.knowledge_catalog import KnowledgeCatalog
from tests.test_book_formats import epub


def setup(tmp_path, data, format):
    registry = BookRegistry(tmp_path / "registry.sqlite", "local")
    catalog = KnowledgeCatalog(tmp_path / "catalog")
    asset = registry.register(Work("work", "Sách", ("Tác giả",)),
                              Edition("edition", "work", "Sách", "vi"), data, format=format)
    catalog.put("source", data)
    args = {"edition_id": "edition", "source_sha256": asset["sha256"], "format": format,
            "logical_key": "source", "revision": 1}
    return registry, catalog, args


def test_markdown_offsets_and_historical_revision(tmp_path):
    text = "# Sách\r\nMở đầu.\r\n## Chương 1\r\nNội dung chính.\r\n"
    r, c, args = setup(tmp_path, text.encode(), "markdown")
    structure = parse_markdown(text, "Sách")
    excerpts = [e for row in analyze_book([x.chapter for x in structure.chapters])["chapters"]
                for e in row["outline"]]
    c.put("source", b"Changed")
    report = resolve_citations(r, c, **args, excerpts=excerpts)
    assert not report["semantic_verified"] and report["revision"] == 1
    for row in report["citations"]:
        segment = row["segments"][0]
        assert text[segment["source_start"]:segment["source_end"]] == row["text"]
    with pytest.raises(ValueError, match="content mismatch"):
        resolve_citations(r, c, **{**args, "revision": 2}, excerpts=excerpts)


def test_epub_exact_spine_and_offsets(tmp_path):
    data = epub()
    r, c, args = setup(tmp_path, data, "epub")
    parsed = parse_epub(data, "Sách")
    excerpts = [e for row in analyze_book(parsed.chapters)["chapters"] for e in row["outline"]]
    report = resolve_citations(r, c, **args, excerpts=excerpts)
    assert report["coordinate_system"] == "extracted_spine_text"
    for row in report["citations"]:
        chapter = next(x for x in parsed.chapters if x.key == row["chapter_key"])
        segment = row["segments"][0]
        assert segment["locator"] == next(x.locator for x in parsed.anchors if x.chapter_key == chapter.key)
        assert chapter.text[segment["source_start"]:segment["source_end"]] == row["text"]


def pdf():
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    for text in ("First page", "Second page"):
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 250 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def test_pdf_cross_page_explicit_separator(tmp_path):
    data = pdf()
    r, c, args = setup(tmp_path, data, "pdf")
    parsed = parse_pdf(data, "Sách")
    chapter = parsed.chapters[0]
    excerpt = Excerpt(chapter.key, digest(chapter.text), 0, len(chapter.text), chapter.text)
    report = resolve_citations(r, c, **args, excerpts=[excerpt])
    segments = report["citations"][0]["segments"]
    assert [s["kind"] for s in segments] == ["source", "inserted_separator", "source"]
    assert [s["locator"] for s in segments if s["kind"] == "source"] == ["page:1", "page:2"]
    assert "".join(chapter.text[s["chapter_start"]:s["chapter_end"]] for s in segments) == excerpt.text


@pytest.mark.parametrize("change", ["edition", "format", "digest", "text", "offset", "duplicate", "revision"])
def test_invalid_reference_rejected(tmp_path, change):
    data = b"First sentence. Second sentence."
    r, c, args = setup(tmp_path, data, "text")
    text = data.decode()
    excerpt = Excerpt(f"{digest(text)[:16]}:1", digest(text), 0, 15, text[:15])
    excerpts = [excerpt]
    if change == "edition":
        args["edition_id"] = "other"
    elif change == "format":
        args["format"] = "epub"
    elif change == "digest":
        args["source_sha256"] = "a" * 64
    elif change == "text":
        excerpts = [replace(excerpt, text="forged")]
    elif change == "offset":
        excerpts = [replace(excerpt, start=-1)]
    elif change == "duplicate":
        excerpts.append(excerpt)
    else:
        args["revision"] = None
    with pytest.raises(ValueError):
        resolve_citations(r, c, **args, excerpts=excerpts)
