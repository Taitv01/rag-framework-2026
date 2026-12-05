"""Bounded, opt-in extractive book analysis over caller-authorized chapter text.

No model, network, filesystem reads, or catalog mutation. An excerpt is not a
verified factual claim; the caller must authorize all supplied chapters.
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
import re
import unicodedata

MAX_CHAPTERS = 128
MAX_CHARS = 2_000_000
MAX_SENTENCES = 50_000
MAX_SENTENCE_CHARS = 4000
MAX_TOPICS = 8
MAX_EVIDENCE_PER_TOPIC = 128
SCHEMA = "book-extractive-v1"
STOP = frozenset("là và của có được các một những trong cho với tại đã khi này đó từ về để không".split())
BOUNDARY = re.compile(r"(?<=[.!?…])\s+|[\r\n]+")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class BookChapter:
    key: str
    title: str
    text: str


@dataclass(frozen=True)
class Excerpt:
    chapter_key: str
    chapter_sha256: str
    start: int
    end: int
    text: str


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def words(text):
    return tuple(WORD.findall(unicodedata.normalize("NFC", text).casefold()))


def _check_chapters(chapters):
    if not isinstance(chapters, (list, tuple)) or not 1 <= len(chapters) <= MAX_CHAPTERS:
        raise ValueError("Invalid chapter count")
    seen = set()
    chars = 0
    for chapter in chapters:
        if not isinstance(chapter, BookChapter):
            raise ValueError("Expected BookChapter")
        if (not isinstance(chapter.key, str) or not chapter.key.strip() or len(chapter.key) > 128
                or "\x00" in chapter.key or chapter.key in seen):
            raise ValueError("Invalid or duplicate chapter key")
        if not isinstance(chapter.title, str) or not chapter.title.strip() or len(chapter.title) > 256:
            raise ValueError("Invalid chapter title")
        if not isinstance(chapter.text, str) or not chapter.text.strip() or "\x00" in chapter.text:
            raise ValueError("Invalid chapter text")
        seen.add(chapter.key)
        chars += len(chapter.text)
        if chars > MAX_CHARS:
            raise ValueError("Book exceeds character budget")
    return chars


def _spans(chapter, fingerprint):
    start = 0
    spans = []

    def add(a, b):
        text = chapter.text[a:b]
        a += len(text) - len(text.lstrip())
        b -= len(text) - len(text.rstrip())
        if a >= b:
            return
        if b - a > MAX_SENTENCE_CHARS:
            raise ValueError("Sentence exceeds extractive bound; normalize source first")
        spans.append(Excerpt(chapter.key, fingerprint, a, b, chapter.text[a:b]))

    for match in BOUNDARY.finditer(chapter.text):
        add(start, match.start())
        start = match.end()
        if len(spans) > MAX_SENTENCES:
            raise ValueError("Too many sentence spans")
    add(start, len(chapter.text))
    if not spans or len(spans) > MAX_SENTENCES:
        raise ValueError("Invalid sentence coverage")
    return spans


def _outline(spans, tokens, title, sections):
    # Bounded, deterministic lexical centrality with title overlap.
    # Partition first to avoid a head-only summary of long chapters.
    terms = [set(row) - STOP for row in tokens]
    counts = Counter(term for row in terms for term in row)
    title_terms = set(words(title)) - STOP

    def score(i):
        row = terms[i]
        if not row:
            return 0.0
        return (sum(math.log1p(counts[t]) for t in sorted(row))
                + 2 * len(row & title_terms)) / math.sqrt(len(row))

    n = len(spans)
    count = min(sections, n)
    return tuple(spans[min(range(i*n//count, (i+1)*n//count),
                           key=lambda j: (-score(j), j))] for i in range(count))


def _topic_match(tokens, phrase):
    width = len(phrase)
    return any(tokens[i:i+width] == phrase for i in range(len(tokens)-width+1))


def analyze_book(chapters, topics=(), *, sections_per_chapter=4, evidence_per_topic=128):
    """Scan every chapter in supplied order; never silently truncate source.

    Outline picks one literal excerpt per equal-count sentence partition.
    Topic index uses exact normalized word sequences, not semantic entailment.
    One first matching excerpt per chapter; report capped omissions explicitly.
    """
    chars = _check_chapters(chapters)
    if type(sections_per_chapter) is not int or not 1 <= sections_per_chapter <= 8:
        raise ValueError("Invalid section budget")
    if type(evidence_per_topic) is not int or not 1 <= evidence_per_topic <= MAX_EVIDENCE_PER_TOPIC:
        raise ValueError("Invalid topic evidence budget")
    if not isinstance(topics, (tuple, list)) or len(topics) > MAX_TOPICS:
        raise ValueError("Invalid topic count")
    phrases = {}
    for topic in topics:
        if not isinstance(topic, str) or not 1 <= len(topic) <= 128:
            raise ValueError("Invalid topic")
        phrase = words(topic)
        if not 1 <= len(phrase) <= 12 or phrase in phrases:
            raise ValueError("Empty or duplicate normalized topic")
        phrases[phrase] = topic
    outlines, total = [], 0
    matches = {phrase: [] for phrase in phrases}
    for chapter in chapters:
        fingerprint = digest(chapter.text)
        spans = _spans(chapter, fingerprint)
        total += len(spans)
        if total > MAX_SENTENCES:
            raise ValueError("Book exceeds sentence budget")
        tokens = [words(span.text) for span in spans]
        outlines.append({"key": chapter.key, "title": chapter.title,
                         "sha256": fingerprint, "characters": len(chapter.text),
                         "sentences": len(spans),
                         "outline": _outline(spans, tokens, chapter.title, sections_per_chapter)})
        for phrase in phrases:
            index = next((i for i, row in enumerate(tokens) if _topic_match(row, phrase)), None)
            if index is not None:
                matches[phrase].append(spans[index])
    topics_out = []
    for phrase, topic in phrases.items():
        found = matches[phrase]
        topics_out.append({"topic": topic, "matching_chapters": len(found),
                           "omitted_chapters": max(0, len(found)-evidence_per_topic),
                           "evidence": tuple(found[:evidence_per_topic])})
    return {"schema": SCHEMA, "scope": "caller_supplied_extractive_text",
            "chapter_count": len(chapters), "characters_scanned": chars,
            "sentences_scanned": total, "chapters": tuple(outlines), "topics": tuple(topics_out)}


def verify_excerpt(excerpt, chapter):
    """Verify exact source identity, version and character offsets."""
    return (isinstance(excerpt, Excerpt) and isinstance(chapter, BookChapter)
            and excerpt.chapter_key == chapter.key
            and excerpt.chapter_sha256 == digest(chapter.text)
            and type(excerpt.start) is int and type(excerpt.end) is int
            and 0 <= excerpt.start < excerpt.end <= len(chapter.text)
            and excerpt.text == chapter.text[excerpt.start:excerpt.end])
