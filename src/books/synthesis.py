"""Conservative chapter/book candidate assembly, not generated synthesis."""
from src.books.abstractive import CandidateClaim, SCHEMA
from src.core.book_intelligence import Excerpt, MAX_SENTENCES, _check_chapters, _spans, digest, words


PROFILES = {"quick": 100, "executive": 500, "standard": 2000, "deep": 5000,
            "comprehensive": 20000}


def _validated_candidates(chapters, report):
    """Validate full candidate report before selection or independent review."""
    chars = _check_chapters(chapters)
    if (not isinstance(report, dict) or report.get("schema") != SCHEMA
            or report.get("complete") is not True or report.get("semantic_verified") is not False):
        raise ValueError("Invalid candidate report")
    rows = report.get("windows")
    if not isinstance(rows, tuple) or not 1 <= len(rows) <= 4096:
        raise ValueError("Invalid candidate windows")
    chapter_rows = []
    cursor = total_sentences = total_claims = 0
    for chapter in chapters:
        fingerprint = digest(chapter.text)
        spans = _spans(chapter, fingerprint)
        total_sentences += len(spans)
        if total_sentences > MAX_SENTENCES:
            raise ValueError("Book exceeds sentence budget")
        boundaries = {0: 0, **{e.start: i for i, e in enumerate(spans[1:], 1)},
                      len(chapter.text): len(spans)}
        original = {(e.start, e.end): e for e in spans}
        offset = 0
        candidates = []
        while cursor < len(rows):
            row = rows[cursor]
            if not isinstance(row, dict):
                raise ValueError("Invalid candidate window")
            if row.get("chapter_key") != chapter.key:
                break
            a, b, n = row.get("start"), row.get("end"), row.get("sentence_count")
            if (row.get("chapter_sha256") != fingerprint
                    or type(a) is not int or type(b) is not int or type(n) is not int
                    or a != offset or not a < b <= len(chapter.text)
                    or a not in boundaries or b not in boundaries
                    or n != boundaries[b]-boundaries[a] or not 1 <= n <= 512):
                raise ValueError("Candidate source coverage mismatch")
            claims = row.get("claims")
            if not isinstance(claims, tuple) or not 1 <= len(claims) <= 8:
                raise ValueError("Invalid window claims")
            seen_claims = set()
            for claim in claims:
                if (not isinstance(claim, CandidateClaim) or claim.status != "unverified_semantics"
                        or not isinstance(claim.text, str) or not claim.text.strip()
                        or len(claim.text) > 1600 or any(ord(c) < 32 for c in claim.text)
                        or not isinstance(claim.evidence, tuple) or not 1 <= len(claim.evidence) <= 8):
                    raise ValueError("Invalid candidate claim")
                normalized = claim.text.strip()
                if normalized in seen_claims:
                    raise ValueError("Duplicate candidate claim within window")
                seen_claims.add(normalized)
                seen_offsets = set()
                for e in claim.evidence:
                    if (not isinstance(e, Excerpt) or type(e.start) is not int or type(e.end) is not int
                            or not a <= e.start < e.end <= b or original.get((e.start, e.end)) != e):
                        raise ValueError("Candidate evidence mismatch")
                    offsets = (e.start, e.end)
                    if offsets in seen_offsets:
                        raise ValueError("Duplicate candidate evidence within claim")
                    seen_offsets.add(offsets)
                count = len(words(claim.text))
                if count == 0:
                    raise ValueError("Empty candidate word count")
                candidates.append((cursor, claim, count))
                total_claims += 1
            offset = b
            cursor += 1
        if offset != len(chapter.text) or not candidates:
            raise ValueError("Incomplete candidate chapter")
        chapter_rows.append(candidates)
    expected = {"chapter_count": len(chapters), "characters_scanned": chars,
                "sentences_scanned": total_sentences, "window_count": cursor, "claim_count": total_claims}
    if cursor != len(rows) or any(type(report.get(k)) is not int or report[k] != v for k, v in expected.items()):
        raise ValueError("Candidate accounting mismatch")

    return chapter_rows, total_claims, len(rows)


def assemble_candidates(chapters, report, *, profile="standard"):
    """Select whole validated claims with balanced chapter coverage and word cap."""
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("Invalid summary profile")
    chapter_rows, total_claims, window_count = _validated_candidates(chapters, report)
    selected = [[] for _ in chapters]
    used = 0
    selected_windows = set()
    # Iterate active chapters only, with each candidate visited once.
    active = list(range(len(chapters)))
    rank = 0
    while active:
        following = []
        for index in active:
            candidates = chapter_rows[index]
            window, claim, count = candidates[rank]
            if used + count <= PROFILES[profile]:
                selected[index].append(claim)
                used += count
                selected_windows.add(window)
            if rank + 1 < len(candidates):
                following.append(index)
        active = following
        rank += 1
    if not any(selected):
        raise ValueError("No whole claim fits summary budget")
    count = sum(map(len, selected))
    return {"schema": "book-candidate-assembly-v1", "profile": profile,
            "word_cap": PROFILES[profile], "word_count": used, "semantic_verified": False,
            "source_complete": True, "selected_claims": count, "omitted_claims": total_claims-count,
            "omitted_windows": window_count-len(selected_windows),
            "omitted_chapters": tuple(c.key for c, items in zip(chapters, selected) if not items),
            "chapters": tuple({"key": c.key, "title": c.title, "claims": tuple(items)}
                              for c, items in zip(chapters, selected))}
