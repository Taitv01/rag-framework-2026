import pytest

from src.books.structure import parse_markdown
from src.core.book_intelligence import analyze_book, digest, verify_excerpt


def test_markdown_preserves_preamble_unicode_crlf_and_offsets():
    text = "# Sách\r\nLời mở đầu.\r\n## Chương một\r\nÝ chính.\r\n## Chương hai\r\nKết luận.\r\n"
    result = parse_markdown(text, "Sách")
    assert result.heading_detected and result.source_sha256 == digest(text)
    assert [x.chapter.title for x in result.chapters] == ["Phần mở đầu", "Chương một", "Chương hai"]
    assert "".join(x.chapter.text for x in result.chapters) == text
    for x in result.chapters:
        assert text[x.start:x.end] == x.chapter.text
    chapters = [x.chapter for x in result.chapters]
    report = analyze_book(chapters, sections_per_chapter=2)
    for record, chapter in zip(report["chapters"], chapters):
        assert all(verify_excerpt(e, chapter) for e in record["outline"])


def test_fenced_headings_are_not_chapters():
    text = "## Một\n" + "\x60\x60\x60md\n## Không phải chương\n\x60\x60\x60\n## Hai\nNội dung."
    result = parse_markdown(text, "Sách")
    assert [x.chapter.title for x in result.chapters] == ["Một", "Hai"]


def test_no_headings_and_whitespace_prefix():
    plain = "Nội dung sách ngắn."
    result = parse_markdown(plain, "Sách")
    assert not result.heading_detected
    assert result.chapters[0].chapter.text == plain
    result = parse_markdown("\n\n## Một\nNội dung.", "Sách")
    assert len(result.chapters) == 1 and result.chapters[0].start == 0


@pytest.mark.parametrize("text", ["", " \n", "a\x00b", "x" * 2_000_001, "## Chương\n" * 129])
def test_invalid_input(text):
    with pytest.raises(ValueError):
        parse_markdown(text, "Sách")
