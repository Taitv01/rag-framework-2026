import pytest

from src.books.local_generator import GenerationBudget, LocalBookGenerator, PILOT_REVISION


def test_framed_budget_and_conservative_reservation():
    budget = GenerationBudget(total=30, context=20, calls=2)
    budget.reserve(8, 6)
    budget.finish(3, 6)
    budget.reserve(8, 6)
    budget.finish(4, 6)
    assert budget.report() == {"actual_input_tokens": 16, "actual_output_tokens": 7,
                               "reserved_tokens": 28, "dispatched_calls": 2}
    with pytest.raises(ValueError, match="budget"):
        budget.reserve(1, 1)


@pytest.mark.parametrize("inputs,outputs", [(15, 6), (0, 2), (2, 0), (True, 1), (1, 1025)])
def test_reject_invalid_reservation(inputs, outputs):
    budget = GenerationBudget(total=30, context=20)
    with pytest.raises(ValueError, match="budget"):
        budget.reserve(inputs, outputs)
    assert budget.dispatched == 0


def test_total_reservation_not_refunded():
    budget = GenerationBudget(total=20, context=20)
    budget.reserve(8, 8)
    budget.finish(1, 8)
    with pytest.raises(ValueError):
        budget.reserve(3, 2)


def test_invalid_completion():
    budget = GenerationBudget()
    budget.reserve(10, 5)
    with pytest.raises(ValueError, match="completion"):
        budget.finish(6, 5)


def test_unsupported_pilot_revision_rejected_before_asset_or_model_load():
    with pytest.raises(ValueError, match="Unsupported local pilot revision"):
        LocalBookGenerator("nonexistent", "0" * 40, {})
    assert len(PILOT_REVISION) == 40
