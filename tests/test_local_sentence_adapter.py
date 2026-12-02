"""Strict extractive selection and abstention contract, no weights needed."""
import pytest

from src.core.integrated_router import Evidence, GenerationInput, GenerationOutput
from src.core.local_sentence_adapter import (
    allowed_selection_tokens, letter_messages, parse_letter_selection, parse_selection,
    prompt_messages, sentence_choices, single_token,
)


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


def test_letter_prompt_and_extraction():
    messages, choices = letter_messages(payload())
    assert list(choices) == ["A", "B", "C"]
    assert "<|im_end|>" not in messages[1]["content"]
    result = parse_letter_selection("A,C", choices, 100, 4)
    assert result.answer == "Doanh thu là 100. [S1]\nLợi nhuận là 80. [S2]"
    assert result.citation_ids == ("S1", "S2")
    assert parse_letter_selection("0", choices, 100, 2).abstained


@pytest.mark.parametrize("raw", ["A,A", "A,Z", "0,A", "A,", "A, B", "S1.1", "answer"])
def test_letter_invalid_not_abstention(raw):
    _, choices = letter_messages(payload())
    result = parse_letter_selection(raw, choices, 100, 3)
    assert not result.answer and not result.abstained and not result.citation_ids


def test_letter_choice_bound():
    long_payload = GenerationInput("question", (
        Evidence("S1", "ns", "a", "\n".join(f"Sentence {i}." for i in range(27))),
    ))
    with pytest.raises(ValueError, match="Too many"):
        letter_messages(long_payload)


def test_grammar_abstain_and_multi():
    labels, comma, abstain, eos = (1, 2, 3, 4, 5), 8, 9, 10
    def allowed(prefix):
        return allowed_selection_tokens(prefix, labels, comma, abstain, eos)
    assert allowed([]) == [1, 2, 3, 4, 5, 9]
    assert allowed([9]) == [10]
    assert allowed([1]) == [10, 8]
    assert allowed([1, 8]) == [2, 3, 4, 5]
    assert allowed([1, 8, 2, 8, 3, 8, 4]) == [10]
    assert allowed_selection_tokens([], (), comma, abstain, eos) == [9]
    assert allowed_selection_tokens([1], (1,), comma, abstain, eos) == [10]


@pytest.mark.parametrize("prefix", [[1, 8, 1], [1, 9], [9, 8], [7],
                                    [1, 8, 2, 8, 3, 8, 4, 8]])
def test_grammar_rejects_invalid_prefix(prefix):
    with pytest.raises(ValueError):
        allowed_selection_tokens(prefix, (1, 2, 3, 4, 5), 8, 9, 10)


def test_single_token_contract():
    class Tokenizer:
        def encode(self, value, **kwargs):
            return [1] if value == "A" else [1, 2]

        def decode(self, ids, **kwargs):
            return "A"
    assert single_token(Tokenizer(), "A") == 1
    with pytest.raises(ValueError):
        single_token(Tokenizer(), "B")
