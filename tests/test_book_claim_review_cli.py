from copy import deepcopy
from dataclasses import asdict, is_dataclass
import json
import os

import pytest

from scripts.book_claim_review import load_input, main, read_json
from src.books.abstractive import generate_candidates
from src.core.book_intelligence import BookChapter


def fixture(tmp_path):
    chapters = [BookChapter("a", "Sách", "Có 120 cuốn sách. Lan sửa cầu.")]
    report = generate_candidates(chapters, lambda r, c: '{"claims":[{"text":"Lan sửa cầu.","evidence":[2]}]}',
                                 len, generator_id="synthetic")
    work = {"work_id": "fixture", "title": "Sách", "edition": "test",
            "source_url": "local:fixture", "rights_basis": "authored fixture"}
    def encode(value):
        if is_dataclass(value):
            return asdict(value)
        raise TypeError("Unexpected object")
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"chapters": chapters, "report": report, "work": work},
                               default=encode, ensure_ascii=False), encoding="utf-8")
    return path


def test_roundtrip_prepare_score(tmp_path, capsys):
    path = fixture(tmp_path)
    bundle_path = tmp_path / "bundle.json"
    main(["prepare", "--input", str(path), "--out", str(bundle_path)])
    bundle = read_json(bundle_path)
    assert bundle["chapters"][0]["claims"][0]["evidence"][0]["text"] == "Lan sửa cầu."
    reviews = []
    for name in ("a", "b"):
        review = tmp_path / f"{name}.json"
        review.write_text(json.dumps({"reviewer_id": name, "bundle_digest": bundle["digest"],
                                     "labels": {"C1.K1": "supported"}}), encoding="utf-8")
        reviews.append(review)
    out = tmp_path / "score.json"
    main(["score", "--input", str(path), "--review-a", str(reviews[0]),
          "--review-b", str(reviews[1]), "--out", str(out)])
    metrics = read_json(out)
    assert metrics["conservative_supported_fraction"] == 1
    assert not metrics["semantic_verified"] and not metrics["production_approved"]
    assert "Lan sửa cầu" not in capsys.readouterr().out
    if os.name == "posix":
        assert bundle_path.stat().st_mode & 0o077 == 0
        assert out.stat().st_mode & 0o077 == 0


def test_refuse_overwrite(tmp_path):
    path = fixture(tmp_path)
    out = tmp_path / "existing.json"
    out.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        main(["prepare", "--input", str(path), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', '{"a":NaN}'])
def test_reject_ambiguous_json(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


@pytest.mark.parametrize("field,value", [("text", "forged"), ("start", True)])
def test_reject_tampered_evidence(tmp_path, field, value):
    path = fixture(tmp_path)
    source = read_json(path)
    source["report"]["windows"][0]["claims"][0]["evidence"][0][field] = value
    path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "bundle.json"
    with pytest.raises(ValueError):
        main(["prepare", "--input", str(path), "--out", str(out)])
    assert not out.exists()


def test_reject_unknown_claim_fields(tmp_path):
    source = read_json(fixture(tmp_path))
    source["report"]["windows"][0]["claims"][0]["verified"] = True
    with pytest.raises(ValueError):
        load_input(source)


@pytest.mark.parametrize("damage,message", [
    ("claim", "Duplicate candidate claim"),
    ("claim_whitespace", "Duplicate candidate claim"),
    ("evidence", "Duplicate candidate evidence"),
])
def test_reject_duplicate_serialized_candidates(tmp_path, damage, message):
    path = fixture(tmp_path)
    source = read_json(path)
    claims = source["report"]["windows"][0]["claims"]
    if damage == "evidence":
        claims[0]["evidence"].append(deepcopy(claims[0]["evidence"][0]))
    else:
        duplicate = deepcopy(claims[0])
        if damage == "claim_whitespace":
            duplicate["text"] = " " + duplicate["text"] + " "
        claims.append(duplicate)
        source["report"]["claim_count"] += 1
    path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "bundle.json"
    with pytest.raises(ValueError, match=message):
        main(["prepare", "--input", str(path), "--out", str(out)])
    assert not out.exists()


def test_assemble_private_reviewed_draft(tmp_path, capsys):
    path = fixture(tmp_path)
    bundle_path = tmp_path / "bundle.json"
    main(["prepare", "--input", str(path), "--out", str(bundle_path)])
    bundle = read_json(bundle_path)
    reviews = []
    for name in ("a", "b"):
        review = tmp_path / f"{name}.json"
        review.write_text(json.dumps({"reviewer_id": name, "bundle_digest": bundle["digest"],
                                     "labels": {"C1.K1": "supported"}}), encoding="utf-8")
        reviews.append(review)
    out = tmp_path / "draft.json"
    args = ["assemble", "--input", str(path), "--review-a", str(reviews[0]),
            "--review-b", str(reviews[1]), "--profile", "quick", "--out", str(out)]
    main(args)
    draft = read_json(out)
    assert draft["selected_claims"] == 1 and draft["word_cap"] == 100
    assert draft["chapters"][0]["claims"][0]["text"] == "Lan sửa cầu."
    assert not draft["semantic_verified"] and not draft["production_approved"]
    assert "Lan sửa cầu" not in capsys.readouterr().out
    if os.name == "posix":
        assert out.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        main(args)


def test_coverage_private_roundtrip(tmp_path, capsys):
    path = fixture(tmp_path)
    bundles = {}
    for command in ("prepare", "prepare-salience"):
        out = tmp_path / (command + ".json")
        main([command, "--input", str(path), "--out", str(out)])
        bundles[command] = read_json(out)
    args = ["coverage", "--input", str(path)]
    for flag, command, labels in (
        ("review-a", "prepare", {"C1.K1": "supported"}),
        ("review-b", "prepare", {"C1.K1": "supported"}),
        ("salience-a", "prepare-salience", {"C1.S1": "other", "C1.S2": "important"}),
        ("salience-b", "prepare-salience", {"C1.S1": "other", "C1.S2": "important"}),
    ):
        review = tmp_path / (flag + ".json")
        review.write_text(json.dumps({"reviewer_id": flag, "bundle_digest": bundles[command]["digest"],
                                     "labels": labels}), encoding="utf-8")
        args.extend(["--" + flag, str(review)])
    out = tmp_path / "coverage.json"
    args.extend(["--out", str(out)])
    main(args)
    result = read_json(out)
    assert result["overall"]["selected_citation_recall"] == 1
    assert not result["semantic_verified"] and not result["production_approved"]
    assert "Lan sửa cầu" not in out.read_text(encoding="utf-8")
    assert "Lan sửa cầu" not in capsys.readouterr().out
    if os.name == "posix":
        assert out.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        main(args)
