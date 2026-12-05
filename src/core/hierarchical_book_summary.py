"""Bounded semantic extractive hierarchy; caller-authorized text only.

The scorer is a trusted local component. Relevance is not entailment.
No generated prose, implicit truncation, tools, files or access decisions.
"""
import math
import time

from src.core.book_intelligence import STOP, _check_chapters, _outline, _spans, digest, words

MAX_PAIRS = 512
MAX_TOKENS = 65536
BATCH_PAIRS = 26
MAX_DEADLINE_MS = 120000


def summarize_hierarchy(chapters, book_title, scorer, *, sections_per_chapter=4,
                        pair_budget=MAX_PAIRS, token_budget=MAX_TOKENS,
                        timeout_ms=MAX_DEADLINE_MS):
    """Rank every sentence in its section, then rank section winners per chapter.

    scorer(pairs, remaining_tokens, deadline_ns) returns (scores, charged_tokens).
    Trusted scorer must enforce token budget before inference, including all
    pair tokens. A section hit must not lose exact chapter-title coverage
    relative to the equal-partition lexical baseline. This ranking guard does
    not mask scoring failures; failure returns no partial report.
    """
    chars = _check_chapters(chapters)
    if not isinstance(book_title, str) or not book_title.strip() or len(book_title) > 256:
        raise ValueError("Invalid book title")
    for value, maximum in ((sections_per_chapter, 8), (pair_budget, MAX_PAIRS),
                           (token_budget, MAX_TOKENS), (timeout_ms, MAX_DEADLINE_MS)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError("Invalid hierarchy budget")
    deadline = time.monotonic_ns() + timeout_ms * 1_000_000
    planned = []
    total_sentences = total_pairs = 0
    for chapter in chapters:
        spans = _spans(chapter, digest(chapter.text))
        n = len(spans)
        count = min(n, sections_per_chapter)
        total_sentences += n
        total_pairs += n + count
        if total_pairs > pair_budget:
            raise ValueError("Hierarchy pair budget exceeded before scoring")
        planned.append((chapter, spans, count))

    charged = scored = 0

    def rank(query, spans):
        nonlocal charged, scored
        scores = []
        for offset in range(0, len(spans), BATCH_PAIRS):
            if time.monotonic_ns() >= deadline:
                raise TimeoutError("Hierarchy deadline")
            batch = spans[offset:offset+BATCH_PAIRS]
            remaining = token_budget - charged
            if remaining < len(batch):
                raise ValueError("Hierarchy token budget exhausted")
            values, tokens = scorer([(query, item.text) for item in batch], remaining, deadline)
            if time.monotonic_ns() >= deadline:
                raise TimeoutError("Hierarchy deadline")
            if (type(tokens) is not int or not len(batch) <= tokens <= remaining
                    or len(values) != len(batch) or any(not math.isfinite(x) for x in values)):
                raise ValueError("Invalid scorer accounting or scores")
            charged += tokens
            scored += len(batch)
            scores.extend(values)
        return spans[min(range(len(spans)), key=lambda i: (-scores[i], i))]

    records = []
    overview = []
    for chapter, spans, count in planned:
        n = len(spans)
        query = f"Luận điểm chính của chương: {chapter.title}"
        semantic = tuple(rank(query, spans[i*n//count:(i+1)*n//count]) for i in range(count))
        title_terms = set(words(chapter.title)) - STOP
        if title_terms:
            token_rows = [words(span.text) for span in spans]
            lexical = _outline(spans, token_rows, chapter.title, count)

            def coverage(span):
                return len(title_terms.intersection(words(span.text)))

            sections = tuple(base if coverage(base) > coverage(candidate) else candidate
                             for base, candidate in zip(lexical, semantic, strict=True))
        else:
            sections = semantic
        winner = rank(f"Luận điểm chính của sách {book_title}, chương {chapter.title}", sections)
        records.append({"key": chapter.key, "title": chapter.title,
                        "sentences_scanned": n, "sections": sections})
        overview.append(winner)
    if scored != total_pairs:
        raise RuntimeError("Incomplete hierarchy scoring")
    return {"schema": "book-semantic-extractive-v2", "scope": "caller_authorized_extracts",
            "chapter_count": len(chapters), "characters_scanned": chars,
            "sentences_scanned": total_sentences, "scored_pairs": scored,
            "input_tokens": charged, "chapters": tuple(records), "overview": tuple(overview)}
