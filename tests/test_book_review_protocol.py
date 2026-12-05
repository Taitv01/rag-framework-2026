from dataclasses import replace

import pytest

from src.books.review_protocol import evaluate_review, prepare_review
from src.core.book_intelligence import BookChapter

WORK = {"work_id": "synthetic-test", "title": "Tài liệu giả lập", "edition": "test-v1",
        "source_url": "local:synthetic", "rights_basis": "authored test fixture"}


def fixture():
    chapters = [BookChapter("a", "Quản lý", "Cần lập kế hoạch. Chiếc bút màu xanh. Kiểm tra tiến độ. Cửa sổ mở."),
                BookChapter("b", "Đánh giá", "Đo kết quả thực tế. Căn phòng nhỏ. Sửa lỗi có hệ thống. Bàn màu trắng.")]
    bundle = prepare_review(chapters, WORK)
    labels = {s["id"]: ("important" if i % 2 == 0 else "other")
              for c in bundle["chapters"] for i, s in enumerate(c["sentences"])}
    reviews = [{"reviewer_id": name, "bundle_digest": bundle["digest"], "labels": dict(labels)}
               for name in ("fixture-a", "fixture-b")]
    return chapters, bundle, reviews


def test_freeze_and_metrics_without_approval():
    chapters, bundle, reviews = fixture()
    assert bundle == prepare_review(chapters, WORK)
    assert bundle["digest"] != prepare_review([replace(chapters[0], title="Khác"), chapters[1]], WORK)["digest"]
    result = evaluate_review(chapters, WORK, reviews, sections=4)
    assert result["agreed_important"] == 4 and result["agreed_other"] == 4
    assert result["resolved_fraction"] == 1
    assert result["v1"] == result["v22"]
    assert result["v1"]["true_positive"] == 4 and result["v1"]["false_positive"] == 4
    assert result["v1"]["precision_resolved"] == .5
    assert result["v1"]["recall_resolved"] == 1
    assert not result["reviewer_independence_verified"] and not result["production_approved"]


def test_disagreement_is_not_a_correct_prediction():
    chapters, _, reviews = fixture()
    reviews[1]["labels"]["C1.S1"] = "other"
    reviews[0]["labels"]["C2.S2"] = reviews[1]["labels"]["C2.S2"] = "uncertain"
    result = evaluate_review(chapters, WORK, reviews, sections=4)
    assert result["unresolved"] == 2 and result["resolved_fraction"] == .75
    assert result["exact_label_agreement"] == .875
    assert result["v1"]["unresolved_selected"] == 2
    assert result["v1"]["true_positive"] == 3


@pytest.mark.parametrize("kind", ["same", "missing", "extra", "unknown", "stale", "edited", "edition", "all_uncertain"])
def test_reject_invalid_reviews(kind):
    chapters, _, reviews = fixture()
    work = dict(WORK)
    if kind == "same":
        reviews[1]["reviewer_id"] = "FIXTURE-A"
    elif kind == "missing":
        del reviews[1]["labels"]["C1.S1"]
    elif kind == "extra":
        reviews[1]["labels"]["C9.S1"] = "important"
    elif kind == "unknown":
        reviews[1]["labels"]["C1.S1"] = "maybe"
    elif kind == "stale":
        reviews[1]["bundle_digest"] = "old"
    elif kind == "edited":
        chapters[0] = replace(chapters[0], text=chapters[0].text + " Mới.")
    elif kind == "edition":
        work["edition"] = "different"
    else:
        for r in reviews:
            r["labels"] = {k: "uncertain" for k in r["labels"]}
    with pytest.raises(ValueError):
        evaluate_review(chapters, work, reviews)


def test_review_limits_and_rights_metadata():
    with pytest.raises(ValueError, match="sentence budget"):
        prepare_review([BookChapter("a", "A", "Câu. " * 513)], WORK)
    with pytest.raises(ValueError, match="metadata"):
        prepare_review([BookChapter("a", "A", "Câu.")], {**WORK, "rights_basis": ""})
