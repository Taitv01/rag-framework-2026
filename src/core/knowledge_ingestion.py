"""Deterministic, opt-in multi-format ingestion for Knowledge Library v2.

Parsers run locally on trusted documents, not in a security sandbox.
"""
from pathlib import Path, PurePosixPath
import tempfile
import unicodedata
import zipfile

from langchain_core.documents import Document

from src.core.document_loader import DocumentLoader
from src.core.knowledge_catalog import MAX_CONTENT_BYTES
from src.core.library_manager import DocumentClassifier


TEXT_SUFFIXES = {".txt", ".text", ".md", ".markdown"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx", ".html", ".htm", ".csv", ".json"}
MAX_EXTRACTED_CHARS = 4_000_000
MAX_SECTIONS = 20_000
MAX_DOCX_UNCOMPRESSED = 128 * 1024 * 1024
PARSER_VERSION = 1


def extract_catalog_documents(key, content):
    """Extract text and whitelisted positional metadata from immutable bytes."""
    suffix = PurePosixPath(key).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("Unsupported catalog document format")
    if not isinstance(content, bytes) or len(content) > MAX_CONTENT_BYTES:
        raise ValueError("Invalid catalog content size")
    if suffix in TEXT_SUFFIXES:
        # Preserve previous text/Markdown extraction semantics.
        docs = [Document(page_content=content.decode("utf-8-sig"), metadata={})]
    else:
        with tempfile.TemporaryDirectory(prefix="knowledge-extract-") as tmp:
            path = Path(tmp) / ("input" + suffix)
            path.write_bytes(content)
            if suffix == ".docx":
                with zipfile.ZipFile(path) as archive:
                    entries = archive.infolist()
                    if (len(entries) > MAX_SECTIONS
                            or sum(entry.file_size for entry in entries) > MAX_DOCX_UNCOMPRESSED):
                        raise ValueError("DOCX expansion limit exceeded")
            docs = DocumentLoader(encoding="utf-8-sig").load(path)
    result = []
    total = 0
    for doc in docs:
        if not doc.page_content.strip():
            continue
        total += len(doc.page_content)
        if total > MAX_EXTRACTED_CHARS or len(result) >= MAX_SECTIONS:
            raise ValueError("Extracted document limit exceeded")
        metadata = {field: doc.metadata[field] for field in
                    ("page_number", "total_pages", "row_number", "item_index", "title")
                    if field in doc.metadata}
        result.append(Document(page_content=doc.page_content, metadata=metadata))
    if not result:
        raise ValueError("Empty or image-only document; OCR required for scanned pages")
    return result


def ingest_document(catalog, logical_key, content, category=None, metadata=None):
    """Validate/extract before commit; classify and enqueue the original bytes.

    Category override is a catalog label, never a filesystem path. The same
    extractor is used by the index sink; no user-supplied paths are opened.
    """
    key = catalog._key(logical_key)
    docs = extract_catalog_documents(key, content)
    suffix = PurePosixPath(key).suffix.lower()
    text = "\n".join(doc.page_content for doc in docs)
    normalized = unicodedata.normalize("NFC", text)
    file_type = DocumentLoader.SUPPORTED_EXTENSIONS[suffix]
    predicted, tags = DocumentClassifier.classify(
        normalized, file_type=file_type, filename=PurePosixPath(key).name)
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary")
    record_metadata = {
        "parser_version": PARSER_VERSION,
        "file_type": file_type,
        "tags": tags,
        "summary": " ".join(normalized[:400].split()),
        "sections": len(docs),
        "extracted_chars": len(text),
        "user": metadata or {},
    }
    return catalog.put(key, content, predicted if category is None else category, record_metadata)
