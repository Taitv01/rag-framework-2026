"""Hierarchy tests use a deterministic fake; real scores are tested in CI."""
import time

import pytest

from src.core.book_intelligence import BookChapter, verify_excerpt
from src.core.hierarchical_book_summary import summarize_hierarchy


def chapters():
    return [BookChapter("a", "Quản lý", "Chi tiết một. Trọng tâm thứ nhất. Chi tiết hai. Trọng tâm thứ hai."),
            BookChapter("b", "Tổ chức", "Chi tiết ba. Trọng tâm thứ ba. Chi tiết bốn. Trọng tâm thứ tư.")]


def scorer(pairs, remaining, deadline):
    return [float("Trọng tâm" in text) for _, text in pairs], len(pairs) * 10


def test_all_sentences_scored_and_hierarchy_provenance():
    source = chapters()
    report = summarize_hierarchy(source, "Công việc", scorer, sections_per_chapter=2)
    assert report["sentences_scanned"] == 8
    assert report["scored_pairs"] == 12
    assert report["input_tokens"] == 120
    assert len(report["overview"]) == 2
    for chapter, record, overview in zip(source, report["chapters"], report["overview"]):
        assert len(record["sections"]) == 2
        assert all("Trọng tâm" in excerpt.text and verify_excerpt(excerpt, chapter)
                   for excerpt in record["sections"])
        assert overview in record["sections"]
    assert report == summarize_hierarchy(source, "Công việc", scorer, sections_per_chapter=2)


def test_pair_budget_preflight_no_calls():
    def forbidden(*args):
        pytest.fail("Scorer must not be called")
    with pytest.raises(ValueError, match="pair budget"):
        summarize_hierarchy(chapters(), "Sách", forbidden, pair_budget=3)


@pytest.mark.parametrize("bad", [([0], 1), ([float("nan")] * 2, 20), ([0, 0], 0),
                                  ([0, 0], 999999)])
def test_invalid_scoring_fails_closed(bad):
    with pytest.raises(ValueError):
        summarize_hierarchy(chapters(), "Sách", lambda *args: bad, sections_per_chapter=2)


def test_token_exhaustion_and_deadline():
    with pytest.raises(ValueError):
        summarize_hierarchy(chapters(), "Sách", scorer, token_budget=1)
    def slow(pairs, remaining, deadline):
        while time.monotonic_ns() < deadline:
            time.sleep(0.001)
        return scorer(pairs, remaining, deadline)
    with pytest.raises(TimeoutError):
        summarize_hierarchy(chapters(), "Sách", slow, timeout_ms=5)


def test_batch_bound_and_full_coverage():
    source = [BookChapter("a", "Tài liệu", "Câu nội dung. " * 55)]
    sizes = []
    def counted(pairs, remaining, deadline):
        sizes.append(len(pairs))
        return scorer(pairs, remaining, deadline)
    report = summarize_hierarchy(source, "Sách", counted, sections_per_chapter=1)
    assert sizes == [26, 26, 3, 1]
    assert report["scored_pairs"] == 56
