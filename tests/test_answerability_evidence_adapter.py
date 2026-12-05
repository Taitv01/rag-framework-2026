"""Answerability span boundaries, ambiguity and independent calibration."""
import math

import pytest

from src.core.answerability_evidence_adapter import Span, best_span, calibrate_reader, select_reader, requires_reader, consensus


def test_only_context_span_and_null_score():
    result = best_span([2, 999, 4, 0, 999], [2, 999, 0, 5, 999],
                       [None, None, (0, 2), (3, 7), None], "12 ngày", 0)
    assert result == Span(5, "12 ngày")


def test_negative_null_margin():
    assert best_span([5, 1], [5, 1], [None, (0, 3)], "abc", 0) == Span(-8, "abc")


@pytest.mark.parametrize("starts,offsets", [([0, math.nan], [None, (0, 3)]),
                                           ([0, 1], [None, (0, 9)]),
                                           ([0, 1], [None, None])])
def test_invalid_span_input(starts, offsets):
    with pytest.raises(ValueError):
        best_span(starts, [0, 1], offsets, "abc", 0)


def test_calibration_rejects_false_positive_and_reports_recall():
    rows = [{"relevant": x} for x in (True, True, True, True, False, False, False, False)]
    threshold, report = calibrate_reader(rows, [Span(x, "abc") for x in (4, 3, 2, 1, -4, 0, 1, -2)])
    assert threshold == 1.25
    assert report["dev_recall"] == 0.75
    with pytest.raises(ValueError):
        calibrate_reader(rows[:4], [Span(1, "abc")] * 4)


def test_select_abstains_on_ambiguous_or_low_score():
    assert select_reader({"a": Span(4, "abc"), "b": Span(2, "def")}, 1) == ("a",)
    assert select_reader({"a": Span(4, "abc"), "b": Span(3.8, "def")}, 1) == ()
    assert select_reader({"a": Span(0, "abc")}, 1) == ()


@pytest.mark.parametrize("query,expected", [
    ("quy trình bảo dưỡng máy công nghiệp", False),
    ("lịch bảo trì thiết bị", False),
    ("Khi nào phải kiểm tra thiết bị?", True),
    ("Bao lâu phải bảo dưỡng máy", True),
    ("So sánh thời hạn lưu và thời hạn xử lý.", False),
    ("ABC-123", False),
])
def test_reader_intent_is_not_word_count_alone(query, expected):
    assert requires_reader(query) is expected


def test_consensus_requires_same_evidence():
    assert consensus(("S1.1",), ("S1.1",)) == ("S1.1",)
    assert not consensus(("S1.1",), ("S1.2",))
    assert not consensus(("S1.1",), ())
    assert not consensus((), ("S1.1",))
