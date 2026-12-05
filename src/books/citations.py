"""Resolve literal excerpts against freshly parsed authorized catalog bytes.

No inference, entailment, authorization grant, remote fetch or index writes.
Trusted files and operator only. Never accept caller-supplied page maps.
"""
from hashlib import sha256

from src.books.formats import SourceAnchor, parse_epub, parse_pdf
from src.books.structure import parse_markdown
from src.core.book_intelligence import BookChapter, Excerpt, _check_chapters, digest, verify_excerpt

MAX_CITATIONS = 512


def _parse(content, format, title, chapter_level, chapter_starts):
    if format == "pdf":
        parsed = parse_pdf(content, title, chapter_starts=chapter_starts)
        return parsed.chapters, parsed.anchors, "extracted_page_text", parsed.empty_pages
    if format == "epub":
        parsed = parse_epub(content, title)
        return parsed.chapters, parsed.anchors, "extracted_spine_text", ()
    text = content.decode("utf-8")
    if format == "markdown":
        structure = parse_markdown(text, title, chapter_level=chapter_level)
        return (tuple(s.chapter for s in structure.chapters),
                tuple(SourceAnchor(s.chapter.key, "document", 0, len(s.chapter.text))
                      for s in structure.chapters), "original_utf8_decoded_text", ())
    chapter = BookChapter(f"{digest(text)[:16]}:1", title, text)
    _check_chapters([chapter])
    return (chapter,), (SourceAnchor(chapter.key, "document", 0, len(text)),), "original_utf8_decoded_text", ()


def resolve_citations(registry, catalog, *, edition_id, source_sha256, format,
                      logical_key, revision, excerpts, chapter_level=2, chapter_starts=None):
    """Reparse immutable bytes and resolve at most 512 literal excerpts.

    PDF page numbers are physical 1-based indexes, not printed labels.
    Multi-page ranges explicitly separate inserted newlines from source text.
    Coordinates are Unicode characters, not original byte/glyph locations.
    Caller authorizes historical revision, registry and requested edition.
    """
    if type(revision) is not int or revision < 1:
        raise ValueError("Explicit positive catalog revision required")
    if not isinstance(excerpts, (list, tuple)) or not 1 <= len(excerpts) <= MAX_CITATIONS:
        raise ValueError("Invalid citation count")
    if not isinstance(logical_key, str) or not logical_key.strip() or len(logical_key) > 1024 or "\x00" in logical_key:
        raise ValueError("Invalid catalog key")
    if format != "pdf" and chapter_starts is not None:
        raise ValueError("PDF chapter starts only")
    if format != "markdown" and chapter_level != 2:
        raise ValueError("Markdown chapter level only")
    asset = registry.asset_identity(edition_id, source_sha256, format)
    content = catalog.read(logical_key, revision=revision)
    if (type(content) is not bytes or len(content) != asset["bytes"]
            or sha256(content).hexdigest() != source_sha256):
        raise ValueError("Catalog content mismatch")
    chapters, anchors, coordinates, empty_pages = _parse(
        content, format, asset["edition"]["title"], chapter_level, chapter_starts)
    _check_chapters(chapters)
    by_key = {c.key: c for c in chapters}
    by_anchor = {c.key: [] for c in chapters}
    offsets = {}
    offset = 0
    for chapter in chapters:
        offsets[chapter.key] = offset
        offset += len(chapter.text)
    for anchor in anchors:
        by_anchor[anchor.chapter_key].append(anchor)
    results = []
    seen = set()
    for excerpt in excerpts:
        if not isinstance(excerpt, Excerpt) or not isinstance(excerpt.chapter_key, str):
            raise ValueError("Invalid excerpt")
        chapter = by_key.get(excerpt.chapter_key)
        if chapter is None or not verify_excerpt(excerpt, chapter):
            raise ValueError("Excerpt source or version mismatch")
        key = (excerpt.chapter_key, excerpt.start, excerpt.end)
        if key in seen:
            raise ValueError("Duplicate excerpt")
        seen.add(key)
        segments = []
        cursor = excerpt.start
        for a in by_anchor[chapter.key]:
            start, end = max(excerpt.start, a.start), min(excerpt.end, a.end)
            if start >= end:
                continue
            if start > cursor:
                if format != "pdf" or chapter.text[cursor:start] != "\n" * (start-cursor):
                    raise ValueError("Unmapped excerpt characters")
                segments.append({"kind": "inserted_separator", "chapter_start": cursor,
                                 "chapter_end": start})
            if start < cursor:
                raise ValueError("Overlapping source anchors")
            source_start, source_end = start-a.start, end-a.start
            if format in ("markdown", "text"):
                source_start += offsets[chapter.key]
                source_end += offsets[chapter.key]
            segments.append({"kind": "source", "locator": a.locator,
                             "chapter_start": start, "chapter_end": end,
                             "source_start": source_start, "source_end": source_end})
            cursor = end
        if cursor < excerpt.end:
            if format != "pdf" or chapter.text[cursor:excerpt.end] != "\n" * (excerpt.end-cursor):
                raise ValueError("Unmapped excerpt characters")
            segments.append({"kind": "inserted_separator", "chapter_start": cursor,
                             "chapter_end": excerpt.end})
        if not any(s["kind"] == "source" for s in segments):
            raise ValueError("Excerpt has no source text")
        results.append({"chapter_key": chapter.key, "chapter_title": chapter.title,
                        "chapter_sha256": digest(chapter.text), "start": excerpt.start,
                        "end": excerpt.end, "text": excerpt.text, "segments": tuple(segments)})
    return {"schema": "edition-citation-v1", "scope": asset["scope"],
            "work_id": asset["work_id"], "edition_id": edition_id,
            "catalog_id": catalog.catalog_id, "logical_key": logical_key, "revision": revision,
            "source_sha256": source_sha256, "format": format, "coordinate_system": coordinates,
            "parse_options": {"chapter_level": chapter_level, "chapter_starts": chapter_starts},
            "empty_pdf_pages": empty_pages, "citations": tuple(results),
            "semantic_verified": False}
