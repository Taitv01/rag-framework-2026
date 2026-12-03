from dataclasses import replace
import json

import pytest

from src.books.abstractive import generate_candidates
from src.books.synthesis import assemble_candidates
from src.core.book_intelligence import BookChapter, verify_excerpt


def count(text):
    return len(text.encode("utf-8"))


def fake(request, cap):
    return json.dumps({"claims": [{"text": "Một ý chính " * 10, "evidence": [1]}]}, ensure_ascii=False)


def source():
    return [BookChapter(str(i), f"Chương {i}", "Một câu. " * 8) for i in range(3)]


def report(chapters):
    return generate_candidates(chapters, fake, count, generator_id="synthetic", max_sentences=2)


def test_quick_cap_and_chapter_balance():
    chapters = source()
    original = report(chapters)
    result = assemble_candidates(chapters, original, profile="quick")
    assert result["word_count"] == 90
    assert result["selected_claims"] == 3 and result["omitted_claims"] == 9
    assert result["omitted_windows"] == 9 and not result["omitted_chapters"]
    assert not result["semantic_verified"]
    for c, row in zip(chapters, result["chapters"]):
        assert all(verify_excerpt(e, c) for claim in row["claims"] for e in claim.evidence)


def test_deep_preserves_all_candidates():
    chapters = source()
    result = assemble_candidates(chapters, report(chapters), profile="deep")
    assert result["selected_claims"] == 12 and result["omitted_claims"] == 0


@pytest.mark.parametrize("damage", ["missing", "wrong_hash", "fake_evidence", "verified", "wrong_total"])
def test_reject_corruption(damage):
    chapters = source()
    original = report(chapters)
    rows = list(original["windows"])
    first = dict(rows[0])
    if damage == "missing":
        rows.pop(0)
    elif damage == "wrong_hash":
        first["chapter_sha256"] = "0" * 64
        rows[0] = first
    elif damage in ("fake_evidence", "verified"):
        claim = first["claims"][0]
        first["claims"] = (replace(claim, evidence=(replace(claim.evidence[0], text="fake"),))
                           if damage == "fake_evidence" else replace(claim, status="verified"),)
        rows[0] = first
    else:
        original["claim_count"] = 0
    original["windows"] = tuple(rows)
    with pytest.raises(ValueError):
        assemble_candidates(chapters, original)
