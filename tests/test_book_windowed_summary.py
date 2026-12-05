import pytest

from src.books.structure import parse_markdown
from src.books.windowed_summary import reduce_windows, summarize_windows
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



def test_verified_reduction_full_chapter_coverage():
    chapters = [BookChapter("a", "Quản lý", "Một câu. " * 100 + "Kết luận quản lý."),
                BookChapter("b", "Tổ chức", "Hai câu. " * 100 + "Kết luận tổ chức.")]
    report = summarize_windows(chapters, byte_count, max_sentences=8)
    reduced = reduce_windows(chapters, report, byte_count, max_sentences=8)
    assert reduced["window_count"] == report["window_count"]
    assert reduced["sentences_scanned"] == 202
    assert [r["key"] for r in reduced["chapters"]] == ["a", "b"]
    for chapter, record in zip(chapters, reduced["chapters"]):
        assert len(record["outline"]) == 4
        assert all(verify_excerpt(e, chapter) for e in record["outline"])
    assert reduced == reduce_windows(chapters, report, byte_count, max_sentences=8)


@pytest.mark.parametrize("mutation", ["gap", "stale", "wrong_units", "forged_excerpt", "wrong_total", "reorder"])
def test_reduction_rejects_corrupted_report(mutation):
    from dataclasses import replace
    chapters = [BookChapter("a", "Sách", "Một câu. Hai câu. Ba câu. Bốn câu.")]
    report = summarize_windows(chapters, byte_count, max_sentences=1)
    windows = list(report["windows"])
    if mutation == "gap":
        windows.pop(1)
    elif mutation == "stale":
        chapters[0] = replace(chapters[0], text=chapters[0].text+" Mới.")
    elif mutation == "wrong_units":
        windows[0] = replace(windows[0], input_units=1)
    elif mutation == "forged_excerpt":
        windows[0] = replace(windows[0], outline=(replace(windows[0].outline[0], text="Sai."),))
    elif mutation == "wrong_total":
        report["sentences_scanned"] += 1
    elif mutation == "reorder":
        windows.reverse()
    report["windows"] = tuple(windows)
    with pytest.raises(ValueError):
        reduce_windows(chapters, report, byte_count, max_sentences=1)
