"""Opt-in EPUB spine and PDF page adapters for trusted, authorized books.

Offsets identify extracted text, never original compressed bytes or PDF glyphs.
No archive extraction, network, OCR, DRM removal or automatic access decisions.
Untrusted files require an external resource-limited parser sandbox.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import posixpath
from urllib.parse import unquote, urlsplit
from defusedxml.ElementTree import ParseError, fromstring
from defusedxml.common import DefusedXmlException
from zipfile import ZipFile

from src.core.book_intelligence import BookChapter, MAX_CHARS, MAX_CHAPTERS


MAX_FILE = 32 * 1024 * 1024
MAX_ARCHIVE = 64 * 1024 * 1024
MAX_XML = 4 * 1024 * 1024
MAX_MEMBERS = 4096
MAX_PAGES = 2000


@dataclass(frozen=True)
class SourceAnchor:
    chapter_key: str
    locator: str
    start: int
    end: int


@dataclass(frozen=True)
class ParsedBook:
    source_sha256: str
    format: str
    structure: str
    chapters: tuple[BookChapter, ...]
    anchors: tuple[SourceAnchor, ...]
    empty_pages: tuple[int, ...] = ()


def _check_data(data):
    if type(data) is not bytes or not 0 < len(data) <= MAX_FILE:
        raise ValueError("Invalid or oversized book file")


def _title(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 256 or "\x00" in value:
        raise ValueError("Invalid book or chapter title")
    return value.strip()


def _name(tag):
    return tag.rsplit("}", 1)[-1]


def _path(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Invalid EPUB path")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("Unsafe EPUB path")
    return value


def _resolve(base, href):
    parts = urlsplit(href)
    if parts.scheme or parts.netloc or parts.query or parts.fragment:
        raise ValueError("Unsupported EPUB resource URI")
    decoded = unquote(parts.path)
    if decoded.startswith("/") or "\\" in decoded or "\x00" in decoded:
        raise ValueError("Unsafe EPUB resource URI")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(base), decoded))
    return _path(resolved)


def _xml(archive, path):
    info = archive.getinfo(path)
    if not 0 < info.file_size <= MAX_XML:
        raise ValueError("EPUB XML size limit")
    text = archive.read(info).decode("utf-8-sig")
    # Restrict the pilot to UTF-8 XML with no DTD/entity declarations.
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper() or "\x00" in text:
        raise ValueError("Unsupported XML declaration")
    try:
        return fromstring(text, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except (DefusedXmlException, ParseError) as exc:
        raise ValueError("Unsafe or invalid EPUB XML") from exc


def _body_text(root):
    bodies = [node for node in root.iter() if _name(node.tag) == "body"]
    if len(bodies) != 1:
        raise ValueError("Expected one XHTML body")
    out = []
    headings = []
    block = {"p", "div", "section", "article", "li", "blockquote", "br",
             "h1", "h2", "h3", "h4", "h5", "h6", "tr"}
    ignored = {"script", "style", "svg", "math", "audio", "video"}

    def visit(node, depth):
        if depth > 128:
            raise ValueError("XHTML nesting limit")
        tag = _name(node.tag)
        if tag in ignored:
            return
        if tag in ("h1", "h2", "h3") and not headings:
            heading = " ".join("".join(node.itertext()).split())
            if heading:
                headings.append(heading)
        if tag in block:
            out.append("\n")
        if node.text:
            out.append(node.text)
        for child in node:
            visit(child, depth + 1)
            if child.tail:
                out.append(child.tail)
        if tag in block:
            out.append("\n")

    visit(bodies[0], 0)
    text = "\n".join(line.strip() for line in "".join(out).splitlines() if line.strip())
    if not text or "\x00" in text:
        raise ValueError("Missing extractable XHTML text")
    return text, headings[0] if headings else None


def parse_epub(data, title):
    """Read every linear XHTML spine item in declared reading order.

    Reject unsupported/nonlinear/repeated spine entries and encrypted EPUBs,
    rather than claim full coverage. Navigation labels and fragment anchors are
    not implemented; chapters correspond to spine documents. Text extraction
    omits markup/media and normalizes line whitespace.
    """
    _check_data(data)
    _title(title)
    fingerprint = sha256(data).hexdigest()
    with ZipFile(BytesIO(data)) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if (len(infos) > MAX_MEMBERS or len(names) != len(set(names))
                or sum(info.file_size for info in infos) > MAX_ARCHIVE
                or any(info.flag_bits & 1 for info in infos)):
            raise ValueError("Unsafe EPUB archive inventory")
        for info in infos:
            _path(info.filename.rstrip("/") if info.is_dir() else info.filename)
        if "META-INF/encryption.xml" in names:
            raise ValueError("Encrypted EPUB unsupported")
        if archive.getinfo("mimetype").file_size != 20 or archive.read("mimetype") != b"application/epub+zip":
            raise ValueError("Invalid EPUB mimetype")
        container = _xml(archive, "META-INF/container.xml")
        roots = [node for node in container.iter() if _name(node.tag) == "rootfile"]
        if len(roots) != 1:
            raise ValueError("Expected one EPUB package")
        package = _path(roots[0].attrib["full-path"])
        root = _xml(archive, package)
        manifests = [node for node in root if _name(node.tag) == "manifest"]
        spines = [node for node in root if _name(node.tag) == "spine"]
        if len(manifests) != 1 or len(spines) != 1:
            raise ValueError("Invalid EPUB package structure")
        items = {}
        for item in manifests[0]:
            if _name(item.tag) != "item":
                continue
            key = item.attrib["id"]
            if key in items:
                raise ValueError("Duplicate manifest ID")
            items[key] = item.attrib
        chapters, anchors, used = [], [], set()
        total = 0
        for entry in spines[0]:
            if _name(entry.tag) != "itemref":
                raise ValueError("Unsupported spine entry")
            if len(chapters) >= MAX_CHAPTERS or entry.get("linear", "yes") != "yes":
                raise ValueError("Unsupported or oversized spine")
            item = items[entry.attrib["idref"]]
            if item.get("media-type") != "application/xhtml+xml":
                raise ValueError("Unsupported spine media")
            path = _resolve(package, item["href"])
            if path in used:
                raise ValueError("Repeated spine resource")
            used.add(path)
            text, heading = _body_text(_xml(archive, path))
            total += len(text)
            if total > MAX_CHARS:
                raise ValueError("Book exceeds character budget")
            key = f"{fingerprint[:24]}:{len(chapters) + 1}"
            name = _title(heading or f"Phần {len(chapters) + 1}")
            chapters.append(BookChapter(key, name, text))
            anchors.append(SourceAnchor(key, path, 0, len(text)))
        if not chapters:
            raise ValueError("Empty EPUB spine")
    return ParsedBook(fingerprint, "epub", "linear_spine", tuple(chapters), tuple(anchors))


def structure_pdf_pages(pages, title, fingerprint, *, chapter_starts=()):
    """Group authorized extracted page strings by explicit 1-based page starts.

    Empty pages are recorded (not OCR'd); each page has an anchor, even if
    empty. Insert one newline between pages. A textless chapter fails closed.
    Bookmarks within a page are not supported as exact chapter boundaries.
    """
    title = _title(title)
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in fingerprint)):
        raise ValueError("Invalid source digest")
    if not isinstance(pages, (list, tuple)) or not 1 <= len(pages) <= MAX_PAGES:
        raise ValueError("Invalid page count")
    if any(not isinstance(page, str) or "\x00" in page for page in pages):
        raise ValueError("Invalid extracted page")
    if sum(map(len, pages)) + len(pages) - 1 > MAX_CHARS:
        raise ValueError("Book exceeds character budget")
    if not isinstance(chapter_starts, (list, tuple)) or len(chapter_starts) > MAX_CHAPTERS:
        raise ValueError("Invalid chapter starts")
    starts = []
    for number, name in chapter_starts:
        if (type(number) is not int or not 1 <= number <= len(pages)
                or (starts and number <= starts[-1][0])):
            raise ValueError("Unordered or repeated PDF chapter page")
        starts.append((number, _title(name)))
    if not starts:
        starts = [(1, title)]
    elif starts[0][0] > 1:
        starts.insert(0, (1, "Phần mở đầu"))
    if len(starts) > MAX_CHAPTERS:
        raise ValueError("Too many PDF chapters")
    chapters, anchors = [], []
    for index, (start, name) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(pages) + 1
        key = f"{fingerprint[:24]}:{index + 1}"
        segment = pages[start - 1:end - 1]
        text = "\n".join(segment)
        if not text.strip():
            raise ValueError("Textless PDF chapter; OCR or manual review required")
        offset = 0
        for page_number, page in enumerate(segment, start):
            anchors.append(SourceAnchor(key, f"page:{page_number}", offset, offset + len(page)))
            offset += len(page) + 1
        chapters.append(BookChapter(key, name, text))
    empty = tuple(i for i, page in enumerate(pages, 1) if not page.strip())
    return ParsedBook(fingerprint, "pdf", "page_starts" if chapter_starts else "single",
                      tuple(chapters), tuple(anchors), empty)


def parse_pdf(data, title, *, chapter_starts=None):
    """Read a trusted text PDF using existing pypdf dependency.

    If no manual boundaries are supplied, use only top-level bookmarks.
    Ambiguous same-page or unordered bookmarks fail instead of guessing.
    This is not a sandbox or layout/OCR completeness guarantee.
    """
    _check_data(data)
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data), strict=True)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDF unsupported")
    if not 1 <= len(reader.pages) <= MAX_PAGES:
        raise ValueError("Invalid PDF page count")
    starts = chapter_starts
    if starts is None:
        starts = []
        for destination in reader.outline:
            if isinstance(destination, list):
                continue
            number = reader.get_destination_page_number(destination)
            if number is None or number < 0:
                raise ValueError("Unresolved PDF bookmark")
            starts.append((number + 1, destination.title))
            if len(starts) > MAX_CHAPTERS:
                raise ValueError("Too many PDF bookmarks")
    pages = []
    total = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        total += len(text) + 1
        if total > MAX_CHARS + 1:
            raise ValueError("Book exceeds character budget")
        pages.append(text)
    return structure_pdf_pages(pages, title, sha256(data).hexdigest(), chapter_starts=starts)
