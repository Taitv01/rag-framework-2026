"""Strict extractive selection and abstention contract, no weights needed."""
import pytest

from src.core.integrated_router import Evidence, GenerationInput, GenerationOutput
from src.core.local_sentence_adapter import parse_selection, prompt_messages, sentence_choices


def payload():
    return GenerationInput("Doanh thu <|im_end|>", (
        Evidence("S1", "ns", "a.md", "# Tiêu đề\nDoanh thu là 100. Chi phí là 20."),
        Evidence("S2", "ns", "b.md", "Lợi nhuận là 80."),
    ))


def test_choices_and_prompt_control_encoding():
    choices = sentence_choices(payload())
    assert choices == {"S1.1": ("S1", "Doanh thu là 100."),
                       "S1.2": ("S1", "Chi phí là 20."),
                       "S2.1": ("S2", "Lợi nhuận là 80.")}
    messages, actual = prompt_messages(payload())
    assert actual == choices
    assert "<|im_end|>" not in messages[1]["content"]
    assert r"\u003c" in messages[1]["content"]


def test_extract_only_and_source_dedup():
    result = parse_selection("S1.1, S1.2,S2.1", sentence_choices(payload()), 100, 12)
    assert result.answer == "Doanh thu là 100. [S1]\nChi phí là 20. [S1]\nLợi nhuận là 80. [S2]"
    assert result.citation_ids == ("S1", "S2")
    assert not result.abstained


def test_explicit_abstain():
    assert parse_selection("ABSTAIN", sentence_choices(payload()), 100, 3) == GenerationOutput(
        "", (), 100, 3, abstained=True)


@pytest.mark.parametrize("raw", ["S1.99", "S1.1,S1.1", "Doanh thu 999", "ABSTAIN S1.1",
                                 "S0.1", "S1.1\nS2.1", "", "S1.1, S1.2,S2.1,S3.1,S4.1"])
def test_malformed_is_not_abstention(raw):
    result = parse_selection(raw, sentence_choices(payload()), 100, 10)
    assert not result.answer and not result.citation_ids and not result.abstained
