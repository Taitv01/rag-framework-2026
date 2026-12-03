"""Bounded full-source windowed extraction; not semantic or generated prose."""
from dataclasses import dataclass

from src.core.book_intelligence import (
    MAX_SENTENCES, _check_chapters, _outline, _spans, digest, words,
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
