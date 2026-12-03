from io import BytesIO
from zipfile import ZipFile

import pytest

from src.books.formats import parse_epub, parse_pdf, structure_pdf_pages
from src.books.windowed_summary import summarize_windows, reduce_windows
from src.core.book_intelligence import verify_excerpt


def epub(*, href="text/a.xhtml", second_linear="yes", body=None, extra=None):
    out = BytesIO()
    with ZipFile(out, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>')
        z.writestr("OPS/book.opf", f'<package><manifest><item id="a" href="{href}" media-type="application/xhtml+xml"/>'
                   '<item id="b" href="text/b.xhtml" media-type="application/xhtml+xml"/></manifest>'
                   f'<spine><itemref idref="b"/><itemref idref="a" linear="{second_linear}"/></spine></package>')
        z.writestr("OPS/text/a.xhtml", body or "<html><body><h1>Hai</h1><p>Kết luận cuối sách.</p></body></html>")
        z.writestr("OPS/text/b.xhtml", "<html><body><h1>Một</h1><p>Ý chính <em>tiếng Việt</em>.</p><script>ignore</script></body></html>")
        if extra:
            z.writestr(extra, "bad")
    return out.getvalue()


def test_epub_spine_order_unicode_and_anchors():
    result = parse_epub(epub(), "Sách")
    assert [c.title for c in result.chapters] == ["Một", "Hai"]
    assert "Ý chính tiếng Việt." in result.chapters[0].text
    assert "ignore" not in result.chapters[0].text
    assert [a.locator for a in result.anchors] == ["OPS/text/b.xhtml", "OPS/text/a.xhtml"]
    for chapter, anchor in zip(result.chapters, result.anchors):
        assert anchor.chapter_key == chapter.key
        assert chapter.text[anchor.start:anchor.end] == chapter.text
    def counter(text):
        return len(text.encode("utf-8"))

    report = summarize_windows(result.chapters, counter)
    reduced = reduce_windows(result.chapters, report, counter)
    assert all(verify_excerpt(e, c) for row, c in zip(reduced["chapters"], result.chapters)
               for e in row["outline"])


@pytest.mark.parametrize("kwargs", [
    {"href": "https://example.invalid/a.xhtml"},
    {"href": "../../../outside.xhtml"},
    {"second_linear": "no"},
    {"body": '<!DOCTYPE html [<!ENTITY a "bad">]><html><body>&a;</body></html>'},
    {"body": '<!DOCTYPE html SYSTEM "https://example.invalid/external.dtd"><html><body>A</body></html>'},
    {"body": '<html><body>&unknown;</body></html>'},
    {"body": '<html><body>Broken</html>'},
    {"extra": "../outside"},
    {"extra": "META-INF/encryption.xml"},
])
def test_epub_reject_unsupported_or_unsafe(kwargs):
    with pytest.raises(ValueError):
        parse_epub(epub(**kwargs), "Sách")


def test_pdf_page_anchors_and_empty_page_reporting():
    pages = ["Mở đầu.", "", "Chương hai.", "Kết luận."]
    result = structure_pdf_pages(pages, "Sách", "a" * 64, chapter_starts=[(3, "Hai")])
    assert [c.title for c in result.chapters] == ["Phần mở đầu", "Hai"]
    assert result.empty_pages == (2,)
    assert len(result.anchors) == 4
    by_key = {c.key: c for c in result.chapters}
    for i, a in enumerate(result.anchors):
        assert by_key[a.chapter_key].text[a.start:a.end] == pages[i]
        assert a.locator == f"page:{i + 1}"


@pytest.mark.parametrize("starts", [[(2, "A"), (2, "B")], [(0, "A")], [(3, "A")]])
def test_pdf_reject_invalid_starts(starts):
    with pytest.raises(ValueError):
        structure_pdf_pages(["A", "B"], "Sách", "a" * 64, chapter_starts=starts)


def test_pdf_reject_textless_document():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    out = BytesIO()
    writer.write(out)
    with pytest.raises(ValueError, match="OCR"):
        parse_pdf(out.getvalue(), "Sách")


def test_pdf_real_text_and_bookmark():
    from pypdf import PdfWriter
    from pypdf.generic import (
        DecodedStreamObject, DictionaryObject, NameObject,
    )

    writer = PdfWriter()
    for text in ("First chapter.", "Second chapter."):
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 250 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_outline_item("One", 0)
    writer.add_outline_item("Two", 1)
    out = BytesIO()
    writer.write(out)
    result = parse_pdf(out.getvalue(), "Book")
    assert [c.title for c in result.chapters] == ["One", "Two"]
    assert "First chapter." in result.chapters[0].text
    assert "Second chapter." in result.chapters[1].text
    assert [a.locator for a in result.anchors] == ["page:1", "page:2"]
