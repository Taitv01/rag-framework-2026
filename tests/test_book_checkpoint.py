import sqlite3
from contextlib import closing

import pytest

from src.books import checkpoint
from src.books.windowed_summary import reduce_windows, summarize_windows
from src.core.book_intelligence import BookChapter


def counter(text):
    return len(text.encode("utf-8"))


def chapters():
    return [BookChapter(str(i), f"Chương {i}", "Ý chính tiếng Việt. Kết luận cuối chương.")
            for i in range(4)]


def run(path, source=None, **kwargs):
    return checkpoint.process_book(path, chapters() if source is None else source,
                                   counter, counter_id="utf8-v1", **kwargs)


def test_pause_resume_matches_uninterrupted_and_skips_selection(tmp_path, monkeypatch):
    path = tmp_path / "job.sqlite"
    first = run(path, step_limit=2)
    assert not first["complete"] and first["result"] is None
    assert first["completed_chapters"] == first["new_chapters"] == 2
    original = checkpoint.summarize_windows
    called = []

    def spy(source, *args, **kwargs):
        called.append(source[0].key)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(checkpoint, "summarize_windows", spy)
    resumed = run(path)
    expected = reduce_windows(chapters(), summarize_windows(chapters(), counter), counter)
    assert resumed["complete"] and resumed["result"] == expected
    assert resumed["new_chapters"] == resumed["reused_chapters"] == 2
    assert called == ["2", "3"]
    again = run(path)
    assert again["new_chapters"] == 0 and again["reused_chapters"] == 4
    assert called == ["2", "3"]
    assert again["result"] == expected


def test_failure_then_resume(tmp_path, monkeypatch):
    path = tmp_path / "job.sqlite"
    original = checkpoint.summarize_windows

    def fail(source, *args, **kwargs):
        if source[0].key == "2":
            raise RuntimeError("simulated interruption")
        return original(source, *args, **kwargs)

    monkeypatch.setattr(checkpoint, "summarize_windows", fail)
    with pytest.raises(RuntimeError, match="interruption"):
        run(path)
    monkeypatch.setattr(checkpoint, "summarize_windows", original)
    result = run(path)
    assert result["complete"] and result["reused_chapters"] == 2


@pytest.mark.parametrize("change", ["text", "order", "title", "policy"])
def test_reject_stale_checkpoint(tmp_path, change):
    path = tmp_path / "job.sqlite"
    run(path, step_limit=1)
    source = chapters()
    kwargs = {}
    if change == "text":
        source[0] = BookChapter("0", source[0].title, "Thay đổi.")
    elif change == "title":
        source[0] = BookChapter("0", "New", source[0].text)
    elif change == "order":
        source.reverse()
    else:
        kwargs["max_units"] = 2048
    with pytest.raises(ValueError, match="source or policy mismatch"):
        run(path, source, **kwargs)


def test_corruption_rejected_and_no_plaintext(tmp_path):
    path = tmp_path / "job.sqlite"
    run(path, step_limit=1)
    with closing(sqlite3.connect(path)) as db:
        payload = db.execute("SELECT payload FROM book_chapter").fetchone()[0]
        assert "Ý chính" not in payload
        with db:
            db.execute("UPDATE book_chapter SET payload='[]'")
    with pytest.raises(ValueError, match="checksum"):
        run(path)


def test_global_budget_preserved_across_resume(tmp_path):
    path = tmp_path / "job.sqlite"
    cap = 2 * counter(chapters()[0].text)
    run(path, step_limit=2, max_total_units=cap)
    with pytest.raises(ValueError, match="aggregate"):
        run(path, max_total_units=cap)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM book_chapter").fetchone()[0] == 2
