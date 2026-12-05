from dataclasses import replace
import sqlite3
from contextlib import closing

import pytest

from src.books.identity import BookRegistry, Edition, Work
from src.core.knowledge_catalog import KnowledgeCatalog

WORK = Work("w1", "Tác phẩm", ("Tác giả",), "series-a", 1)
EDITION = Edition("e1", "w1", "Tác phẩm", "vi", year=1920)


def registry(tmp_path):
    return BookRegistry(tmp_path / "books.sqlite", "library-a")


def test_idempotency_translations_and_exact_bytes(tmp_path):
    r = registry(tmp_path)
    original = r.register(WORK, EDITION, b"content", format="text")
    repeated = r.register(WORK, EDITION, b"content", format="text")
    assert original["asset_added"] and not repeated["asset_added"]
    translated = replace(EDITION, edition_id="e2", language="en", translators=("Translator",))
    second = r.register(WORK, translated, b"content", format="text")
    assert second["exact_byte_matches"] == 2
    assert second["matches"] == (("e1", "text"), ("e2", "text"))
    r.register(WORK, translated, b"different translation", format="text")
    assert [e["edition_id"] for e in r.editions("w1")] == ["e1", "e2"]
    assert r.editions("w1", after="e1", limit=1)[0]["language"] == "en"
    assert registry(tmp_path).editions("w1") == r.editions("w1")


def test_same_title_different_work_never_merged(tmp_path):
    r = registry(tmp_path)
    r.register(WORK, EDITION, b"x", format="text")
    r.register(replace(WORK, work_id="w2", authors=("Khác",), volume=2),
               replace(EDITION, edition_id="e2", work_id="w2"), b"x", format="text")
    assert len(r.editions("w1")) == len(r.editions("w2")) == 1


def test_conflict_rolls_back_new_work(tmp_path):
    r = registry(tmp_path)
    r.register(WORK, EDITION, b"x", format="text")
    with pytest.raises(ValueError, match="Conflicting edition"):
        r.register(replace(WORK, work_id="w2"), replace(EDITION, work_id="w2"), b"y", format="text")
    with closing(sqlite3.connect(r.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM works").fetchone()[0] == 1
    with pytest.raises(ValueError, match="Conflicting work"):
        r.register(replace(WORK, title="Changed"), EDITION, b"x", format="text")


def test_scope_mismatch_rejected(tmp_path):
    r = registry(tmp_path)
    r.register(WORK, EDITION, b"x", format="text")
    with pytest.raises(ValueError, match="scope"):
        BookRegistry(r.path, "other-library")


@pytest.mark.parametrize("work,edition", [
    (replace(WORK, work_id="../x"), EDITION),
    (replace(WORK, volume=0), EDITION),
    (WORK, replace(EDITION, work_id="w2")),
    (WORK, replace(EDITION, language="vi/invalid")),
    (WORK, replace(EDITION, year=True)),
])
def test_invalid_metadata(tmp_path, work, edition):
    with pytest.raises(ValueError):
        registry(tmp_path).register(work, edition, b"x", format="text")


def test_catalog_reference_is_version_bound_and_read_only(tmp_path):
    r = registry(tmp_path)
    asset = r.register(WORK, EDITION, b"original", format="text")
    catalog = KnowledgeCatalog(tmp_path / "catalog")
    catalog.put("book.txt", b"original")
    catalog.put("book.txt", b"changed")
    before = catalog.history("book.txt")
    link = r.verify_catalog_reference(catalog, "e1", asset["sha256"], "book.txt", 1)
    assert link["revision"] == 1 and link["catalog_id"] == catalog.catalog_id
    assert catalog.history("book.txt") == before
    with pytest.raises(ValueError, match="content mismatch"):
        r.verify_catalog_reference(catalog, "e1", asset["sha256"], "book.txt", 2)
    with pytest.raises(ValueError, match="revision"):
        r.verify_catalog_reference(catalog, "e1", asset["sha256"], "book.txt", None)
