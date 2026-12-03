"""Lossless, bounded Markdown chapter detection over caller-authorized text."""
from dataclasses import dataclass
import re

from src.core.book_intelligence import BookChapter, MAX_CHAPTERS, MAX_CHARS, digest


_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class ChapterSpan:
    chapter: BookChapter
    start: int
    end: int


@dataclass(frozen=True)
class BookStructure:
    source_sha256: str
    chapters: tuple[ChapterSpan, ...]
    heading_detected: bool
    source_chars: int


def parse_markdown(text: str, title: str, *, chapter_level: int = 2) -> BookStructure:
    """Recognize explicit ATX headings outside fenced code; preserve every char.

    Offsets refer to the original Python string, not bytes or PDF pages.
    Unstructured text becomes one chapter, explicitly marked as such.
    No file access, model calls, or inferred missing chapter boundaries.
    """
    if not isinstance(text, str) or not text.strip() or "\x00" in text or len(text) > MAX_CHARS:
        raise ValueError("Invalid or oversized book text")
    if not isinstance(title, str) or not title.strip() or "\x00" in title or len(title) > 256:
        raise ValueError("Invalid book title")
    if type(chapter_level) is not int or not 1 <= chapter_level <= 6:
        raise ValueError("Invalid chapter heading level")

    boundaries = []
    offset = 0
    fence = None
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        marker = _FENCE.match(stripped)
        if fence is not None:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = None
        elif marker:
            fence = marker[1]
        else:
            heading = _HEADING.fullmatch(stripped)
            if heading and len(heading[1]) == chapter_level:
                name = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2]).strip()
                if not name or len(name) > 256:
                    raise ValueError("Invalid chapter title")
                boundaries.append((offset, name))
                if len(boundaries) > MAX_CHAPTERS:
                    raise ValueError("Too many chapters")
        offset += len(line)
    detected = bool(boundaries)
    if not detected:
        boundaries = [(0, title)]
    elif boundaries[0][0]:
        first, name = boundaries[0]
        if text[:first].strip():
            boundaries.insert(0, (0, "Phần mở đầu"))
        else:
            boundaries[0] = (0, name)
    if len(boundaries) > MAX_CHAPTERS:
        raise ValueError("Too many chapters including front matter")

    source_hash = digest(text)
    chapters = []
    for index, (start, name) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text)
        chapter = BookChapter(f"{source_hash[:16]}:{index + 1}", name, text[start:end])
        chapters.append(ChapterSpan(chapter, start, end))
    if "".join(item.chapter.text for item in chapters) != text:
        raise RuntimeError("Incomplete source coverage")
    return BookStructure(source_hash, tuple(chapters), detected, len(text))
