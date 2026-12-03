import json

import pytest

from src.books.local_generator import numbered_request


def request():
    text = "Một câu.\nHai câu."
    return {"max_claims": 2, "source_data": {"chapter_title": "Sách", "text": text,
            "sentences": [{"id": 1, "start": 0, "end": 8}, {"id": 2, "start": 9, "end": 17}]}}


def test_numbered_preserves_sentence_text_and_ids():
    obj = json.loads(numbered_request(json.dumps(request())))
    assert obj["source_sentences"] == [{"id": 1, "text": "Một câu."}, {"id": 2, "text": "Hai câu."}]
    assert obj["max_claims"] == 2


@pytest.mark.parametrize("field,value", [("id", 9), ("id", True), ("start", 10), ("end", 16)])
def test_numbered_rejects_bad_offsets(field, value):
    data = request()
    data["source_data"]["sentences"][1][field] = value
    with pytest.raises(ValueError):
        numbered_request(json.dumps(data))
