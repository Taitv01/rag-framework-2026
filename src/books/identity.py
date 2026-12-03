"""Opt-in private book registry. Scope and identity are caller declarations, not authorization."""
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from src.books.checkpoint import _open_private

SCHEMA = "book-identity-v1"
MAX_BYTES = 32 * 1024 * 1024


def _id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("Invalid explicit identifier")
    return value


def _text(value, optional=False):
    if optional and value == "":
        return value
    if (not isinstance(value, str) or not value.strip() or len(value) > 512
            or any(unicodedata.category(c).startswith("C") for c in value)):
        raise ValueError("Invalid bibliographic field")
    return unicodedata.normalize("NFC", value.strip())


def _people(values, required=False):
    if not isinstance(values, tuple) or len(values) > 32 or (required and not values):
        raise ValueError("Invalid contributor list")
    names = tuple(_text(v) for v in values)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate contributors")
    return names


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(content):
    if type(content) is not bytes or not 1 <= len(content) <= MAX_BYTES:
        raise ValueError("Invalid book source bytes")
    return sha256(content).hexdigest()


@dataclass(frozen=True)
class Work:
    work_id: str
    title: str
    authors: tuple[str, ...]
    series_id: str = ""
    volume: int | None = None


@dataclass(frozen=True)
class Edition:
    edition_id: str
    work_id: str
    title: str
    language: str
    publisher: str = ""
    year: int | None = None
    translators: tuple[str, ...] = ()
    edition_label: str = ""


def _work(work):
    if not isinstance(work, Work) or not isinstance(work.series_id, str):
        raise ValueError("Expected Work")
    if work.series_id:
        _id(work.series_id)
        if type(work.volume) is not int or not 1 <= work.volume <= 10000:
            raise ValueError("Invalid series volume")
    elif work.volume is not None:
        raise ValueError("Volume requires series ID")
    return Work(_id(work.work_id), _text(work.title), _people(work.authors, True),
                work.series_id, work.volume)


def _edition(edition):
    if not isinstance(edition, Edition):
        raise ValueError("Expected Edition")
    if not isinstance(edition.language, str) or not re.fullmatch(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8}){0,4}", edition.language):
        raise ValueError("Invalid language tag")
    if edition.year is not None and (type(edition.year) is not int or not 1 <= edition.year <= 9999):
        raise ValueError("Invalid edition year")
    return Edition(_id(edition.edition_id), _id(edition.work_id), _text(edition.title),
                   edition.language.lower(), _text(edition.publisher, True), edition.year,
                   _people(edition.translators), _text(edition.edition_label, True))


class BookRegistry:
    """One private local database per explicit scope; no implicit catalog writes."""

    def __init__(self, path, scope):
        self.path = Path(path).absolute()
        self.scope = _id(scope)
        with closing(_open_private(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS registry_info (id INTEGER PRIMARY KEY CHECK(id=1), scope TEXT NOT NULL, schema_id TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS works (id TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS editions (id TEXT PRIMARY KEY, work_id TEXT NOT NULL REFERENCES works(id), metadata TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS edition_work ON editions(work_id,id)")
            db.execute("CREATE TABLE IF NOT EXISTS assets (edition_id TEXT NOT NULL REFERENCES editions(id), digest TEXT NOT NULL, format TEXT NOT NULL, size INTEGER NOT NULL, PRIMARY KEY(edition_id,digest,format))")
            db.execute("CREATE INDEX IF NOT EXISTS asset_digest ON assets(digest)")
            db.execute("INSERT OR IGNORE INTO registry_info VALUES (1,?,?)", (self.scope, SCHEMA))
            self._check_scope(db)

    def _check_scope(self, db):
        if db.execute("SELECT scope,schema_id FROM registry_info WHERE id=1").fetchone() != (self.scope, SCHEMA):
            raise ValueError("Registry scope or schema mismatch")

    def register(self, work, edition, content, *, format):
        """Atomic immutable metadata registration; exact repeats are idempotent."""
        work, edition = _work(work), _edition(edition)
        if edition.work_id != work.work_id:
            raise ValueError("Edition/work identity mismatch")
        if format not in ("pdf", "epub", "markdown", "text"):
            raise ValueError("Unsupported declared book format")
        fingerprint = _fingerprint(content)
        with closing(_open_private(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            self._check_scope(db)
            work_json, edition_json = _json(asdict(work)), _json(asdict(edition))
            existing = db.execute("SELECT metadata FROM works WHERE id=?", (work.work_id,)).fetchone()
            if existing is not None and existing[0] != work_json:
                raise ValueError("Conflicting work metadata")
            db.execute("INSERT OR IGNORE INTO works VALUES (?,?)", (work.work_id, work_json))
            existing = db.execute("SELECT metadata FROM editions WHERE id=?", (edition.edition_id,)).fetchone()
            if existing is not None and existing[0] != edition_json:
                raise ValueError("Conflicting edition metadata")
            db.execute("INSERT OR IGNORE INTO editions VALUES (?,?,?)", (edition.edition_id, work.work_id, edition_json))
            inserted = db.execute("INSERT OR IGNORE INTO assets VALUES (?,?,?,?)",
                                  (edition.edition_id, fingerprint, format, len(content))).rowcount
            total = db.execute("SELECT COUNT(*) FROM assets WHERE digest=?", (fingerprint,)).fetchone()[0]
            matches = db.execute("SELECT edition_id,format FROM assets WHERE digest=? ORDER BY edition_id,format LIMIT 100",
                                 (fingerprint,)).fetchall()
        return {"scope": self.scope, "work_id": work.work_id, "edition_id": edition.edition_id,
                "sha256": fingerprint, "format": format, "bytes": len(content),
                "asset_added": bool(inserted), "exact_byte_matches": total,
                "matches": tuple(matches), "matches_omitted": max(0, total-100)}

    def editions(self, work_id, *, after="", limit=100):
        _id(work_id)
        if after != "":
            _id(after)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid page limit")
        with closing(_open_private(self.path)) as db:
            self._check_scope(db)
            rows = db.execute("SELECT metadata FROM editions WHERE work_id=? AND id>? ORDER BY id LIMIT ?",
                              (work_id, after, limit)).fetchall()
        return tuple(json.loads(row[0]) for row in rows)

    def verify_catalog_reference(self, catalog, edition_id, source_sha256, logical_key, revision):
        """Match explicitly authorized historical revision bytes. No indexing or access grant."""
        _id(edition_id)
        if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise ValueError("Invalid source digest")
        if not isinstance(logical_key, str) or not logical_key.strip() or len(logical_key) > 1024 or "\x00" in logical_key:
            raise ValueError("Invalid catalog key")
        if type(revision) is not int or revision < 1:
            raise ValueError("Explicit positive catalog revision required")
        with closing(_open_private(self.path)) as db:
            self._check_scope(db)
            row = db.execute("SELECT 1 FROM assets WHERE edition_id=? AND digest=?",
                             (edition_id, source_sha256)).fetchone()
        if row is None:
            raise ValueError("Unknown edition asset")
        content = catalog.read(logical_key, revision=revision)
        if _fingerprint(content) != source_sha256:
            raise ValueError("Catalog content mismatch")
        return {"scope": self.scope, "edition_id": edition_id, "sha256": source_sha256,
                "catalog_id": _id(catalog.catalog_id), "logical_key": logical_key, "revision": revision}


    def asset_identity(self, edition_id, source_sha256, format):
        """Read explicit registered edition/asset metadata, never infer identity."""
        _id(edition_id)
        if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise ValueError("Invalid source digest")
        if format not in ("pdf", "epub", "markdown", "text"):
            raise ValueError("Unsupported declared book format")
        with closing(_open_private(self.path)) as db:
            self._check_scope(db)
            row = db.execute("""
                SELECT e.work_id,e.metadata,a.size FROM assets a JOIN editions e ON e.id=a.edition_id
                WHERE a.edition_id=? AND a.digest=? AND a.format=?
            """, (edition_id, source_sha256, format)).fetchone()
        if row is None:
            raise ValueError("Unknown edition asset or format")
        return {"scope": self.scope, "work_id": row[0], "edition_id": edition_id,
                "sha256": source_sha256, "format": format, "bytes": row[2],
                "edition": json.loads(row[1])}
