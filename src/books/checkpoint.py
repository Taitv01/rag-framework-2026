"""Opt-in local, single-worker chapter checkpoint for lexical book processing.

Caller must authorize source and select a trusted private database path and
counter identity. SQLite commits each chapter separately; no model dispatch,
API, automatic retries, remote storage or malicious-database sandbox.
"""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

from src.books.windowed_summary import BookWindow, reduce_windows, summarize_windows
from src.core.book_intelligence import Excerpt, MAX_SENTENCES, _check_chapters, _spans, digest


SCHEMA = "book-chapter-checkpoint-v1"
MAX_RECORD = 8 * 1024 * 1024


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _report(chapters, windows):
    return {"schema": "book-window-extractive-v1", "chapter_count": len(chapters),
            "characters_scanned": sum(len(c.text) for c in chapters),
            "sentences_scanned": sum(w.sentence_count for w in windows),
            "window_count": len(windows), "input_units": sum(w.input_units for w in windows),
            "windows": tuple(windows)}


def _encode(windows):
    # Persist source offsets, not excerpt plaintext.
    return _json([[w.start, w.end, w.sentence_count, w.input_units,
                   [[e.start, e.end] for e in w.outline]] for w in windows])


def _decode(payload, checksum, chapter, max_windows):
    if not isinstance(payload, str) or len(payload) > MAX_RECORD or digest(payload) != checksum:
        raise ValueError("Checkpoint checksum or size mismatch")
    records = json.loads(payload)
    if not isinstance(records, list) or not 1 <= len(records) <= max_windows:
        raise ValueError("Invalid checkpoint windows")
    fingerprint = digest(chapter.text)
    windows = []
    for row in records:
        if (not isinstance(row, list) or len(row) != 5
                or any(type(x) is not int for x in row[:4])
                or not isinstance(row[4], list) or not 1 <= len(row[4]) <= 8):
            raise ValueError("Invalid checkpoint record")
        a, b, n, units, positions = row
        excerpts = []
        for pair in positions:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(x) is not int for x in pair)
                    or not 0 <= pair[0] < pair[1] <= len(chapter.text)):
                raise ValueError("Invalid checkpoint excerpt")
            start, end = pair
            excerpts.append(Excerpt(chapter.key, fingerprint, start, end, chapter.text[start:end]))
        windows.append(BookWindow(chapter.key, fingerprint, a, b, n, units, tuple(excerpts)))
    return tuple(windows)


def _open_private(db_path):
    """Private local file, not a defense against hostile directory races."""
    path = Path(db_path).absolute()
    if not path.parent.is_dir() or path.is_symlink():
        raise ValueError("Checkpoint requires a trusted local file")
    if not path.exists():
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid checkpoint file")
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise ValueError("Checkpoint file permissions must be private")
    return sqlite3.connect(path, timeout=5)


def process_book(db_path, chapters, count_units, *, counter_id, max_units=4096,
                 max_sentences=128, max_chars=16000, sections=2, max_windows=4096,
                 max_total_units=8_000_000, reduce_sections=4, step_limit=None):
    """Commit whole chapters and resume only for the identical source/policy.

    A pause returns progress only, never an incomplete summary as final.
    Resume revalidates source offsets and counter accounting; it skips lexical
    selection for committed chapters. No silent reset on changed inputs.
    Use one worker per database; database path/permissions are operator-owned.
    Unit totals are input counts, not LLM tokens, money or measured CPU work.
    """
    _check_chapters(chapters)
    if not callable(count_units) or not isinstance(counter_id, str) or not counter_id.strip() or len(counter_id) > 128:
        raise ValueError("Trusted versioned counter required")
    for value, limit in ((max_units, 65536), (max_sentences, 512), (max_chars, 65536),
                         (sections, 8), (max_windows, 8192), (max_total_units, 100_000_000),
                         (reduce_sections, 8)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError("Invalid checkpoint budget")
    if step_limit is not None and (type(step_limit) is not int or step_limit < 1):
        raise ValueError("Invalid step limit")
    # Preflight the global sentence cap before committing anything.
    total_sentences = 0
    identities = []
    for chapter in chapters:
        fingerprint = digest(chapter.text)
        total_sentences += len(_spans(chapter, fingerprint))
        if total_sentences > MAX_SENTENCES:
            raise ValueError("Book exceeds sentence budget")
        identities.append([chapter.key, chapter.title, fingerprint])
    policy = {"counter_id": counter_id, "max_units": max_units, "max_sentences": max_sentences,
              "max_chars": max_chars, "sections": sections, "max_windows": max_windows,
              "max_total_units": max_total_units, "reduce_sections": reduce_sections}
    identity = digest(_json([SCHEMA, identities, policy]))
    common = {"max_units": max_units, "max_sentences": max_sentences,
              "max_chars": max_chars, "max_windows": max_windows}
    all_windows = []
    total_units = new = completed = 0
    with closing(_open_private(db_path)) as conn:
        # Explicit transactions, one durable commit per chapter. No WAL required.
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=FULL")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("CREATE TABLE IF NOT EXISTS book_job (id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS book_chapter (idx INTEGER PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL)")
            row = conn.execute("SELECT identity FROM book_job WHERE id=1").fetchone()
            indices = [r[0] for r in conn.execute("SELECT idx FROM book_chapter ORDER BY idx LIMIT ?", (len(chapters)+1,))]
            if indices != list(range(len(indices))) or len(indices) > len(chapters):
                raise ValueError("Invalid checkpoint prefix")
            if row is None:
                if indices:
                    raise ValueError("Missing checkpoint identity")
                conn.execute("INSERT INTO book_job VALUES (1, ?)", (identity,))
            elif row[0] != identity:
                raise ValueError("Checkpoint source or policy mismatch")

        for index, chapter in enumerate(chapters):
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT length(payload), checksum FROM book_chapter WHERE idx=?", (index,)).fetchone()
                fresh = row is None
                if fresh:
                    if step_limit is not None and new >= step_limit:
                        break
                    report = summarize_windows([chapter], count_units, sections=sections, **common)
                    windows = report["windows"]
                else:
                    if not 1 <= row[0] <= MAX_RECORD:
                        raise ValueError("Checkpoint record too large")
                    payload = conn.execute("SELECT payload FROM book_chapter WHERE idx=?", (index,)).fetchone()[0]
                    windows = _decode(payload, row[1], chapter, max_windows)
                if any(len(w.outline) != min(sections, w.sentence_count) for w in windows):
                    raise ValueError("Checkpoint section count mismatch")
                # Validate both newly produced and persisted windows against source.
                reduce_windows([chapter], _report([chapter], windows), count_units,
                               sections=reduce_sections, **common)
                next_units = total_units + sum(w.input_units for w in windows)
                if len(all_windows) + len(windows) > max_windows or next_units > max_total_units:
                    raise ValueError("Book exceeds aggregate checkpoint budget")
                if fresh:
                    payload = _encode(windows)
                    if len(payload) > MAX_RECORD:
                        raise ValueError("Checkpoint record too large")
                    conn.execute("INSERT INTO book_chapter VALUES (?, ?, ?)",
                                 (index, payload, digest(payload)))
            if fresh:
                new += 1
            all_windows.extend(windows)
            total_units = next_units
            completed += 1
    complete = completed == len(chapters)
    result = None
    if complete:
        result = reduce_windows(chapters, _report(chapters, all_windows), count_units,
                                sections=reduce_sections, **common)
    return {"schema": SCHEMA, "job_identity": identity, "complete": complete,
            "completed_chapters": completed, "total_chapters": len(chapters),
            "new_chapters": new, "reused_chapters": completed-new,
            "input_units": total_units, "result": result}
