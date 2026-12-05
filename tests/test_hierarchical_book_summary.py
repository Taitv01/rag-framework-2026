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


def test_title_coverage_guard_preserves_section_roles_and_provenance():
    source = [BookChapter("a", "Quy trình kiểm kê", "Trưởng nhóm đến sớm. Kiểm kê cần ghi chênh lệch. "
                          "Đối chiếu hồ sơ xong. So sánh bảng đếm với danh sách gốc.")]
    seen = []

    def prefers_distractors(pairs, remaining, deadline):
        seen.extend(pairs)
        return [float(text.startswith(("Trưởng", "So sánh"))) for _, text in pairs], len(pairs)

    report = summarize_hierarchy(source, "Sách", prefers_distractors, sections_per_chapter=2)
    first, second = report["chapters"][0]["sections"]
    assert first.text == "Kiểm kê cần ghi chênh lệch."  # Title-bearing lexical baseline preserved.
    assert second.text == "So sánh bảng đếm với danh sách gốc."  # No lexical anchor: keep semantic winner.
    assert report["overview"] == (second,)
    assert all(verify_excerpt(excerpt, source[0]) for excerpt in (first, second))
    assert [text for _, text in seen[-2:]] == [first.text, second.text]
    assert report["scored_pairs"] == report["input_tokens"] == 6


def test_title_guard_respects_semantics_for_equal_or_better_title_match():
    source = [BookChapter("a", "Vốn dự phòng", "Vốn thường biến động. Vốn cần được phân bổ. "
                          "Quỹ giúp ổn định kế hoạch. Vốn dự phòng giúp chống đứt dòng tiền.")]

    def favors_evidence(pairs, remaining, deadline):
        return [float("cần" in text or "đứt" in text) for _, text in pairs], len(pairs)

    report = summarize_hierarchy(source, "Sách", favors_evidence, sections_per_chapter=2)
    assert [excerpt.text for excerpt in report["chapters"][0]["sections"]] == [
        "Vốn cần được phân bổ.", "Vốn dự phòng giúp chống đứt dòng tiền."
    ]
