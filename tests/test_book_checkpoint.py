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



def test_private_checkpoint_and_symlink_rejection(tmp_path):
    import os
    path = tmp_path / "job.sqlite"
    run(path, step_limit=1)
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
        path.chmod(0o644)
        with pytest.raises(ValueError, match="permissions"):
            run(path)
        path.chmod(0o600)
        link = tmp_path / "linked.sqlite"
        link.symlink_to(path)
        with pytest.raises(ValueError, match="trusted local file"):
            run(link)


def test_process_exit_during_second_chapter_then_resume(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "job.sqlite"
    script = """
import os
import sys
from src.books import checkpoint
from src.core.book_intelligence import BookChapter
source = [BookChapter(str(i), f"Chương {i}", "Ý chính tiếng Việt. Kết luận cuối chương.")
          for i in range(4)]
original = checkpoint.summarize_windows
def interrupted(items, *args, **kwargs):
    if items[0].key == "1":
        os._exit(73)
    return original(items, *args, **kwargs)
checkpoint.summarize_windows = interrupted
checkpoint.process_book(sys.argv[1], source, lambda text: len(text.encode("utf-8")),
                        counter_id="utf8-v1")
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)],
                            timeout=60, check=False, capture_output=True)
    assert result.returncode == 73, result.stderr.decode("utf-8", errors="replace")
    resumed = run(path)
    assert resumed["complete"] and resumed["reused_chapters"] == 1
    assert resumed["new_chapters"] == 3
    assert resumed["result"] == reduce_windows(chapters(), summarize_windows(chapters(), counter), counter)
