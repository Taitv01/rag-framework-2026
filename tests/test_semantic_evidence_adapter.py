"""Cross-encoder policy regression, without downloading weights."""
import math
import pytest

from src.core.semantic_evidence_adapter import calibrate, query_parts, select_sentences, ROUTES


def test_calibration_uses_negative_ceiling():
    rows, scores = [], []
    for route in ROUTES:
        rows.extend([{"route": route, "relevant": x} for x in (True, True, False, False)])
        scores.extend([3, 1, -2, 0])
    thresholds, metrics = calibrate(rows, scores)
    assert thresholds == dict.fromkeys(ROUTES, 0.25)
    assert all(m["dev_recall"] == 1 for m in metrics.values())
    with pytest.raises(ValueError):
        calibrate(rows[:-1], scores[:-1])


@pytest.mark.parametrize("query,route", [("ABC-101", "lexical"), ("giờ mở cửa", "short"),
                                        ("Khi nào bảo tàng mở cửa?", "balanced")])
def test_query_types(query, route):
    assert query_parts(query) == (route, (query,))


def test_compare_decomposition():
    assert query_parts("So sánh giá vé người lớn và giá vé trẻ em.") == (
        "compare", ("giá vé người lớn", "giá vé trẻ em"))
    assert query_parts("So sánh giá vé") == ("compare", ())


CHOICES = {"a": ("S1", "ABC-101 quy định giờ mở cửa."),
           "b": ("S2", "ABC-1010 quy định giá vé."),
           "c": ("S3", "Giá vé trẻ em là 10."),
           "d": ("S4", "Giá vé người lớn là 20.")}
SOURCES = {"a": ("ns", "one"), "b": ("ns", "two"),
           "c": ("ns", "three"), "d": ("ns", "three")}


def test_exact_identifier_boundary():
    assert select_sentences("lexical", ("ABC-101",), CHOICES, SOURCES,
                            [{"a": 2, "b": 5, "c": 6, "d": 7}], 1) == ("a",)


def test_compare_distinct_logical_docs_and_two_sides():
    rows = [{"a": 3, "b": 0, "c": 1, "d": 5}, {"a": 0, "b": 2, "c": 6, "d": 1}]
    assert select_sentences("compare", ("x", "y"), CHOICES, SOURCES, rows, 2) == ("a", "c")
    assert select_sentences("compare", ("x", "y"), CHOICES, SOURCES, rows, 7) == ()


def test_invalid_scores():
    with pytest.raises(ValueError):
        select_sentences("balanced", ("x",), CHOICES, SOURCES, [{"a": 1}], 0)
    with pytest.raises(ValueError):
        select_sentences("balanced", ("x",), CHOICES, SOURCES,
                         [{"a": math.nan, "b": 1, "c": 2, "d": 3}], 0)


def test_abstain_below_threshold():
    assert select_sentences("short", ("x",), CHOICES, SOURCES,
                            [dict.fromkeys(CHOICES, -1)], 0) == ()
