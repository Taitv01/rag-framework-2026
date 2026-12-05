"""Bounded full-source windowed extraction; not semantic or generated prose."""
from dataclasses import dataclass

from src.core.book_intelligence import (
    Excerpt, MAX_SENTENCES, _check_chapters, _outline, _spans, digest, words,
)


@dataclass(frozen=True)
class BookWindow:
    chapter_key: str
    chapter_sha256: str
    start: int
    end: int
    sentence_count: int
    input_units: int
    outline: tuple


def summarize_windows(chapters, count_units, *, max_units=4096, max_sentences=128,
                      max_chars=16000, sections=2, max_windows=4096):
    """Use a trusted counter on each exact source slice before accepting it.

    The caller owns authorization and the counter (e.g. an actual tokenizer).
    Counts exclude any future prompt/response overhead. Split on sentence
    boundaries, retain original offsets, and fail closed on indivisible spans
    or excessive workload. No model calls, hidden truncation or partial report.
    """
    chars = _check_chapters(chapters)
    if not callable(count_units):
        raise ValueError("Trusted input counter required")
    for value, limit in ((max_units, 65536), (max_sentences, 512),
                         (max_chars, 65536), (sections, 8), (max_windows, 8192)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError("Invalid window budget")

    windows = []
    total_sentences = 0
    for chapter in chapters:
        fingerprint = digest(chapter.text)
        spans = _spans(chapter, fingerprint)
        total_sentences += len(spans)
        if total_sentences > MAX_SENTENCES:
            raise ValueError("Book exceeds sentence budget")
        tokens = [words(span.text) for span in spans]
        # Each boundary includes any inter-sentence whitespace in the left window.
        boundaries = [0] + [span.start for span in spans[1:]] + [len(chapter.text)]
        stack = [(0, len(spans))]
        while stack:
            a, b = stack.pop()
            start, end = boundaries[a], boundaries[b]
            count = b - a
            units = None
            if count <= max_sentences and end - start <= max_chars:
                units = count_units(chapter.text[start:end])
                if type(units) is not int or units <= 0:
                    raise ValueError("Invalid input counter result")
            if units is None or units > max_units:
                if count == 1:
                    raise ValueError("Indivisible sentence window exceeds budget")
                mid = (a + b) // 2
                stack.extend(((mid, b), (a, mid)))
                continue
            if len(windows) >= max_windows:
                raise ValueError("Book exceeds window count budget")
            outline = _outline(spans[a:b], tokens[a:b], chapter.title, sections)
            windows.append(BookWindow(chapter.key, fingerprint, start, end,
                                      count, units, outline))

    if (sum(w.end - w.start for w in windows) != chars
            or sum(w.sentence_count for w in windows) != total_sentences):
        raise RuntimeError("Incomplete window accounting")
    return {"schema": "book-window-extractive-v1",
            "chapter_count": len(chapters), "characters_scanned": chars,
            "sentences_scanned": total_sentences, "window_count": len(windows),
            "input_units": sum(w.input_units for w in windows),
            "windows": tuple(windows)}


def reduce_windows(chapters, report, count_units, *, max_units=4096, max_sentences=128,
                   max_chars=16000, max_windows=4096, sections=4):
    """Verify an untrusted window report against authorized source before reduction.

    Recompute exact source boundaries, per-window counts and original excerpt
    identities. Reduce only verified excerpts, retaining chapter order.
    This does not establish semantic salience or authorization by itself.
    """
    chars = _check_chapters(chapters)
    if not callable(count_units):
        raise ValueError("Trusted input counter required")
    for value, limit in ((max_units, 65536), (max_sentences, 512), (max_chars, 65536),
                         (max_windows, 8192), (sections, 8)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError("Invalid reduction budget")
    if not isinstance(report, dict) or report.get("schema") != "book-window-extractive-v1":
        raise ValueError("Invalid window report")
    windows = report.get("windows")
    if not isinstance(windows, (tuple, list)) or not 1 <= len(windows) <= max_windows:
        raise ValueError("Invalid window count")
    cursor = total_sentences = total_units = 0
    records = []
    for chapter in chapters:
        fingerprint = digest(chapter.text)
        spans = _spans(chapter, fingerprint)
        total_sentences += len(spans)
        if total_sentences > MAX_SENTENCES:
            raise ValueError("Book exceeds sentence budget")
        boundaries = {0: 0, **{e.start: i for i, e in enumerate(spans[1:], 1)},
                      len(chapter.text): len(spans)}
        original = {(e.start, e.end): e for e in spans}
        offset = 0
        candidates = []
        count = 0
        while cursor < len(windows):
            w = windows[cursor]
            if not isinstance(w, BookWindow):
                raise ValueError("Invalid window record")
            if w.chapter_key != chapter.key:
                break
            if (w.chapter_sha256 != fingerprint or type(w.start) is not int or type(w.end) is not int
                    or w.start != offset or not w.start < w.end <= len(chapter.text)
                    or w.end-w.start > max_chars or w.start not in boundaries or w.end not in boundaries
                    or type(w.sentence_count) is not int
                    or w.sentence_count != boundaries[w.end]-boundaries[w.start]
                    or not 1 <= w.sentence_count <= max_sentences
                    or type(w.input_units) is not int or not 1 <= w.input_units <= max_units):
                raise ValueError("Window source or budget mismatch")
            units = count_units(chapter.text[w.start:w.end])
            if type(units) is not int or units != w.input_units:
                raise ValueError("Window unit mismatch")
            if not isinstance(w.outline, tuple) or not 1 <= len(w.outline) <= min(8, w.sentence_count):
                raise ValueError("Invalid window outline")
            previous = w.start
            for e in w.outline:
                if (not isinstance(e, Excerpt) or type(e.start) is not int or type(e.end) is not int
                        or not previous <= e.start < e.end <= w.end
                        or original.get((e.start, e.end)) != e):
                    raise ValueError("Window excerpt provenance mismatch")
                previous = e.end
                candidates.append(e)
            offset = w.end
            total_units += units
            cursor += 1
            count += 1
        if offset != len(chapter.text) or not candidates:
            raise ValueError("Incomplete chapter coverage")
        outline = _outline(candidates, [words(e.text) for e in candidates], chapter.title, sections)
        records.append({"key": chapter.key, "sha256": fingerprint, "title": chapter.title,
                        "window_count": count, "candidate_count": len(candidates), "outline": outline})
    expected = {"chapter_count": len(chapters), "characters_scanned": chars,
                "sentences_scanned": total_sentences, "window_count": cursor, "input_units": total_units}
    if cursor != len(windows) or any(type(report.get(k)) is not int or report[k] != v for k, v in expected.items()):
        raise ValueError("Window report accounting mismatch")
    return {"schema": "book-window-reduction-v1", "scope": "verified_lexical_excerpts",
            **expected, "chapters": tuple(records)}
