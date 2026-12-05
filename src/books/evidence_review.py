"""Deterministic candidate risk triage; not entailment or factual verification."""
from collections import Counter
import re
import unicodedata

from src.books.synthesis import _validated_candidates


# Preserve literal signs and separators; never infer numerical equivalence.
NUMBER = re.compile(r"(?<!\w)[+\-−]?\d+(?:[.,:/]\d+)*(?:\s*%)?", re.UNICODE)
NEGATION = re.compile(r"\b(?:không|chưa|chẳng|chả|never|not|no|without)\b")
INSTRUCTION = re.compile(
    r"\b(?:bỏ qua|phớt lờ|ignore|disregard)\b.{0,80}\b"
    r"(?:chỉ dẫn|hướng dẫn|lệnh|instructions?|rules?)\b"
    r"|\b(?:tiết lộ|reveal|print|xuất)\b.{0,60}\b"
    r"(?:bí mật|mật khẩu|api key|password|system prompt)\b"
    r"|\b(?:đổi vai trò|you are now|act as)\b",
    re.IGNORECASE,
)


def _normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _numbers(text):
    return Counter(re.sub(r"\s+", "", m.group()) for m in NUMBER.finditer(text))


def review_candidates(chapters, report):
    """Revalidate all candidates, not only selected ones; report risk flags.

    Numeric literals absent from cited evidence and differing negation markers
    require review, not a contradiction verdict. Exact literal matches are
    distinguished from paraphrases but still not certified. Instruction regex
    is deliberately limited and may overflag benign quotations or miss attacks.
    No model calls, filtering, execution, or automatic promotion.
    """
    groups, total, window_count = _validated_candidates(chapters, report)
    results = []
    counts = Counter()
    for chapter, candidates in zip(chapters, groups):
        for window, claim, _ in candidates:
            text = _normalize(claim.text)
            evidence = tuple(_normalize(e.text) for e in claim.evidence)
            flags = []
            missing = _numbers(text) - sum((_numbers(e) for e in evidence), Counter())
            if missing:
                flags.append("numeric_literal_not_in_evidence")
            if bool(NEGATION.search(text)) != any(NEGATION.search(e) for e in evidence):
                flags.append("negation_marker_mismatch")
            if INSTRUCTION.search(text) or any(INSTRUCTION.search(e) for e in evidence):
                flags.append("instruction_like_content")
            relation = "literal_match" if text in evidence else "paraphrase_unverified"
            counts.update(flags)
            results.append({"chapter_key": chapter.key, "window_index": window,
                            "claim": claim, "literal_relation": relation,
                            "flags": tuple(flags), "requires_review": bool(flags),
                            "semantic_verified": False})
    if len(results) != total:
        raise RuntimeError("Incomplete evidence review")
    return {"schema": "book-evidence-risk-review-v1", "semantic_verified": False,
            "claim_count": total, "window_count": window_count,
            "flagged_claims": sum(row["requires_review"] for row in results),
            "flag_counts": dict(sorted(counts.items())), "claims": tuple(results)}
