import pytest

from src.books.structure import parse_markdown
from src.books.windowed_summary import summarize_windows
from src.core.book_intelligence import BookChapter, verify_excerpt


def byte_count(text):
    return len(text.encode("utf-8"))


def test_large_source_exact_coverage_and_original_citations():
    text = "## Một\r\n" + "Nội dung tiếng Việt.\r\n" * 600 + "Kết luận cuối chương.\n"
    chapters = [s.chapter for s in parse_markdown(text, "Sách").chapters]
    report = summarize_windows(chapters, byte_count, max_units=600, max_sentences=32)
    assert report["sentences_scanned"] > 512
    windows = report["windows"]
    assert len(windows) > 1
    assert windows[0].start == 0 and windows[-1].end == len(text)
    assert all(a.end == b.start for a, b in zip(windows, windows[1:]))
    assert "".join(text[w.start:w.end] for w in windows) == text
    assert all(w.input_units <= 600 and w.sentence_count <= 32 for w in windows)
    assert all(verify_excerpt(e, chapters[0]) and w.start <= e.start < e.end <= w.end
               for w in windows for e in w.outline)
    assert report == summarize_windows(chapters, byte_count, max_units=600, max_sentences=32)


def test_short_and_multiple_chapters():
    chapters = [BookChapter("a", "A", "Một câu."), BookChapter("b", "B", "Hai câu.")]
    report = summarize_windows(chapters, byte_count)
    assert report["window_count"] == 2
    assert [w.chapter_key for w in report["windows"]] == ["a", "b"]
    assert all(w.start == 0 for w in report["windows"])


@pytest.mark.parametrize("counter", [lambda _: 0, lambda _: True, lambda _: -1])
def test_invalid_counter(counter):
    with pytest.raises(ValueError, match="counter"):
        summarize_windows([BookChapter("a", "A", "Một câu.")], counter)


def test_fail_closed_indivisible_and_total_window_limit():
    chapters = [BookChapter("a", "A", "Một câu. Hai câu.")]
    with pytest.raises(ValueError, match="Indivisible"):
        summarize_windows(chapters, byte_count, max_units=2)
    with pytest.raises(ValueError, match="window count"):
        summarize_windows(chapters, byte_count, max_sentences=1, max_windows=1)


def test_no_silent_loss_of_whitespace():
    chapters = [BookChapter("a", "A", "Một câu. " + " " * 100 + "Hai câu.")]
    with pytest.raises(ValueError, match="Indivisible"):
        summarize_windows(chapters, byte_count, max_chars=32)
