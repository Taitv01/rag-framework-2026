"""Synthetic budget reservations; no provider/model execution."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.core.budget_router import AttemptTariff, BudgetRouter, RequestBudget
from src.core.model_selection_router import ModelPolicy, ModelProfile, ModelSelector


TASKS = ("lookup", "compare", "summarize", "extract", "explain")
PROFILES = (
    ModelProfile("a", "llm", "local", 8192, 1024, 1, TASKS, ram_mib=1024),
    ModelProfile("b", "llm", "local", 8192, 1024, 1, TASKS, ram_mib=2048),
    ModelProfile("c", "llm", "remote", 8192, 1024, 1, TASKS),
)
IDS = ("a", "b", "c")
POLICY = ModelPolicy(IDS, IDS, available_ram_mib=4096)
TARIFFS = (AttemptTariff("a", 1_000_000, 2_000_000, 1000),
           AttemptTariff("b", 2_000_000, 2_000_000, 2000),
           AttemptTariff("c", 3_000_000, 3_000_000, 3000))
BUDGET = RequestBudget(10000, 10000, 10000)


def session(policy=POLICY, budget=BUDGET, tariffs=TARIFFS, query="Doanh thu"):
    return BudgetRouter(ModelSelector(PROFILES), tariffs).start(
        query, policy=policy, budget=budget, input_tokens=1000, output_tokens=500)


def test_round_up():
    assert AttemptTariff("a", 1, 1, 100).upper_cost(1, 1) == 2


def test_reserve_and_fallback_charge():
    s = session()
    a = s.reserve(policy=POLICY)
    assert (a.profile_id, a.reserved_cost_microusd, a.timeout_ms) == ("a", 2000, 1000)
    s.finish(a, "not_dispatched")
    b = s.reserve(policy=POLICY)
    assert (b.profile_id, b.reserved_cost_microusd) == ("b", 3000)
    s.finish(b, "success")
    assert s.reserve(policy=POLICY) is None
    assert s.snapshot()["reserved_cost_microusd"] == 5000
    assert s.snapshot()["reserved_tokens"] == 3000


@pytest.mark.parametrize("outcome", ["timeout", "provider_error", "policy_error", "invalid_response", "cancelled"])
def test_ambiguous_failure_is_terminal(outcome):
    s = session()
    permit = s.reserve(policy=POLICY)
    s.finish(permit, outcome)
    assert s.reserve(policy=POLICY) is None
    assert s.snapshot()["reserved_cost_microusd"] == 2000


@pytest.mark.parametrize("budget", [RequestBudget(4999, 10000, 10000),
                                    RequestBudget(10000, 2999, 10000),
                                    RequestBudget(10000, 10000, 10000, 1)])
def test_cumulative_budget(budget):
    s = session(budget=budget)
    permit = s.reserve(policy=POLICY)
    s.finish(permit, "not_dispatched")
    assert s.reserve(policy=POLICY) is None
    assert s.snapshot()["attempts"] == 1


def test_missing_tariff_and_zero_cost():
    assert session(tariffs=()).reserve(policy=POLICY) is None
    zero = AttemptTariff("a", 0, 0, 100)
    assert session(tariffs=(zero,), budget=RequestBudget(0, 2000, 10000)).reserve(
        policy=POLICY).reserved_cost_microusd == 0


def test_policy_recheck_and_no_widen():
    s = session()
    a = s.reserve(policy=POLICY)
    s.finish(a, "not_dispatched")
    assert s.reserve(policy=replace(POLICY, available_ids=("c",))) is None
    s = session(policy=replace(POLICY, allowed_ids=("a",)))
    a = s.reserve(policy=POLICY)
    s.finish(a, "not_dispatched")
    assert s.reserve(policy=POLICY) is None
    s = session()
    assert s.reserve(policy=replace(POLICY, data_class="public", allow_remote=True)) is None


def test_public_remote_opt_in_then_revoked():
    public = replace(POLICY, data_class="public", allow_remote=True, available_ids=("c",))
    assert session(policy=public).reserve(policy=public).profile_id == "c"
    assert session(policy=public).reserve(policy=replace(public, data_class="internal")) is None


def test_deadline_and_permit_timeout(monkeypatch):
    import src.core.budget_router as module
    clock = [0]
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: clock[0])
    s = session(budget=RequestBudget(10000, 10000, 100))
    clock[0] = 30_000_000
    a = s.reserve(policy=POLICY)
    assert a.timeout_ms == 70
    clock[0] = 101_000_000
    s.finish(a, "success")
    assert s.snapshot()["status"] == "deadline_exceeded"
    assert s.reserve(policy=POLICY) is None


def test_double_settlement_and_concurrent_reserve():
    s = session()
    def attempt():
        try:
            return s.reserve(policy=POLICY)
        except RuntimeError:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        permits = list(pool.map(lambda _: attempt(), range(8)))
    permits = [p for p in permits if p]
    assert len(permits) == 1
    a = permits[0]
    with pytest.raises(RuntimeError):
        s.finish(replace(a), "success")
    s.finish(a, "success")
    with pytest.raises(RuntimeError):
        s.finish(a, "success")


def test_review_no_attempt():
    assert session(query="Xóa toàn bộ tài liệu").reserve(policy=POLICY) is None


@pytest.mark.parametrize("values", [(-1, 1, 1), (1, 0, 1), (1, 1, 0), (True, 1, 1)])
def test_invalid_budget(values):
    with pytest.raises(ValueError):
        RequestBudget(*values)
