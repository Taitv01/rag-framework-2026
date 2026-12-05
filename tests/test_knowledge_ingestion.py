"""Multi-format ingestion, classification and input boundary checks."""
from io import BytesIO

import pytest
from docx import Document as WordDocument
from pypdf import PdfWriter

from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_ingestion import extract_catalog_documents, ingest_document


@pytest.mark.parametrize("key,content,expected", [
    ("a.txt", "Truyện cổ tích Thạch Sanh".encode(), "Thạch Sanh"),
    ("a.md", "# Nghiên cứu thuật toán".encode(), "Nghiên cứu"),
    ("a.html", "<h1>Báo cáo</h1><script>hidden</script><p>doanh thu</p>".encode(), "doanh thu"),
    ("a.csv", "name,value\ndoanh thu,100\nlợi nhuận,20".encode(), "100"),
    ("a.json", '[{"topic":"nghiên cứu"},{"topic":"embedding"}]'.encode(), "embedding"),
])
def test_formats(key, content, expected):
    docs = extract_catalog_documents(key, content)
    assert expected in "\n".join(doc.page_content for doc in docs)
    assert all("absolute_source" not in doc.metadata and "source" not in doc.metadata for doc in docs)
    if key.endswith(".html"):
        assert "hidden" not in docs[0].page_content


def test_docx(tmp_path):
    word = WordDocument()
    word.add_paragraph("Báo cáo tài chính doanh thu lợi nhuận")
    buffer = BytesIO()
    word.save(buffer)
    catalog = KnowledgeCatalog(tmp_path)
    record = ingest_document(catalog, "finance.docx", buffer.getvalue(), metadata={"revision": 99})
    assert record["category"] == "báo_cáo_tài_chính"
    assert record["revision"] == 1
    assert record["metadata"]["user"]["revision"] == 99
    assert catalog.read("finance.docx") == buffer.getvalue()


def test_pdf_text_extraction():
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 700 Td (Financial report) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = BytesIO()
    writer.write(buf)
    docs = extract_catalog_documents("report.pdf", buf.getvalue())
    assert "Financial report" in docs[0].page_content
    assert docs[0].metadata["page_number"] == 1


def test_invalid_does_not_commit(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    for key, content in (("bad.bin", b"bad"), ("empty.txt", b" "), ("bad.json", b"{"),
                         ("bad.txt", b"\xff")):
        with pytest.raises(ValueError):
            ingest_document(catalog, key, content)
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    buf = BytesIO()
    writer.write(buf)
    with pytest.raises(ValueError, match="OCR required"):
        ingest_document(catalog, "scan.pdf", buf.getvalue())
    assert catalog.list_active() == []
    assert catalog.pending_index_count() == 0


def test_metadata_and_idempotent_classification(tmp_path):
    catalog = KnowledgeCatalog(tmp_path)
    content = "Tiếng Việt: nghiên cứu thuật toán RAG embedding".encode()
    first = ingest_document(catalog, "paper.txt", content)
    assert first["category"] == "học_tập_nghiên_cứu"
    assert "Tiếng Việt" in first["metadata"]["tags"]
    assert ingest_document(catalog, "paper.txt", content) == first
    assert ingest_document(catalog, "paper.txt", content, category="custom")["revision"] == 2
