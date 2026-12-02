"""Per-request conservative attempt budget, independent of model execution.

Trusted callers supply full prompt token bounds and vetted model tariffs and
must enforce adapter timeouts/output limits. No provider calls or credentials.
Amounts are integer micro-USD; failed attempts consume their full reservation.
"""
from dataclasses import dataclass
import threading
import time
from types import MappingProxyType

from src.core.model_selection_router import ModelPolicy, ModelSelector, _identifier, _integer


@dataclass(frozen=True)
class AttemptTariff:
    profile_id: str
    input_per_million: int
    output_per_million: int
    timeout_ms: int

    def __post_init__(self):
        _identifier(self.profile_id, "profile ID")
        _integer(self.input_per_million, 0, 10**12, "input tariff")
        _integer(self.output_per_million, 0, 10**12, "output tariff")
        _integer(self.timeout_ms, 1, 600_000, "attempt timeout")

    def upper_cost(self, input_tokens, output_tokens):
        # Round UP separately; price units are micro-USD per million tokens.
        _integer(input_tokens, 1, 10_000_000, "input tokens")
        _integer(output_tokens, 1, 10_000_000, "output tokens")
        return ((input_tokens * self.input_per_million + 999_999) // 1_000_000
                + (output_tokens * self.output_per_million + 999_999) // 1_000_000)


@dataclass(frozen=True)
class RequestBudget:
    max_cost_microusd: int
    max_total_tokens: int
    max_elapsed_ms: int
    max_attempts: int = 2

    def __post_init__(self):
        _integer(self.max_cost_microusd, 0, 10**12, "cost budget")
        _integer(self.max_total_tokens, 1, 100_000_000, "token budget")
        _integer(self.max_elapsed_ms, 1, 600_000, "elapsed budget")
        _integer(self.max_attempts, 1, 8, "attempt budget")


@dataclass(frozen=True)
class AttemptPermit:
    number: int
    profile_id: str
    input_tokens: int
    max_output_tokens: int
    reserved_cost_microusd: int
    timeout_ms: int


# Unknown failures (including timeouts with unknown remote completion) stop.
# Only a trusted adapter may classify a confirmed pre-dispatch failure.
RETRYABLE = frozenset(("not_dispatched", "unavailable_before_dispatch"))
TERMINAL = frozenset(("success", "timeout", "provider_error", "policy_error",
                      "invalid_response", "cancelled"))


class BudgetRouter:
    """Build a single-use session from the existing model selection policy."""

    def __init__(self, selector, tariffs):
        if not isinstance(selector, ModelSelector):
            raise ValueError("Trusted model selector required")
        if (not isinstance(tariffs, (list, tuple)) or len(tariffs) > 64
                or any(not isinstance(t, AttemptTariff) for t in tariffs)):
            raise ValueError("Invalid tariff registry")
        if len({t.profile_id for t in tariffs}) != len(tariffs):
            raise ValueError("Duplicate tariff")
        if any(t.profile_id not in selector._profiles for t in tariffs):
            raise ValueError("Unknown tariff profile")
        self._selector = selector
        self._tariffs = MappingProxyType({t.profile_id: t for t in tariffs})

    def start(self, query, *, policy, budget, input_tokens, output_tokens):
        if not isinstance(budget, RequestBudget):
            raise ValueError("Trusted request budget required")
        selection = self._selector.select_llm(query, policy=policy,
                                              input_tokens=input_tokens, output_tokens=output_tokens)
        return BudgetSession(self._selector, self._tariffs, query, policy, selection,
                             budget, input_tokens, output_tokens)


class BudgetSession:
    """One in-memory request ledger; serial attempts and conservative charging.

    The current policy is rechecked on every reservation, intersected with the
    original eligible IDs. The caller cannot add an originally denied model.
    No automatic retries, cross-process quota or asynchronous cancellation.
    """

    def __init__(self, selector, tariffs, query, policy, selection, budget, input_tokens, output_tokens):
        self._selector, self._tariffs = selector, tariffs
        self._query, self._policy, self._budget = query, policy, budget
        self._input, self._output = input_tokens, output_tokens
        self._ordered = ((selection.selected_id,) + selection.alternatives
                         if selection.selected_id is not None else ())
        self._status = "ready" if self._ordered else selection.status
        self._started = time.monotonic_ns()
        self._lock = threading.Lock()
        self._attempted = []
        self._active = None
        self._reserved_cost = 0
        self._reserved_tokens = 0

    def _remaining_ms(self):
        elapsed = (time.monotonic_ns() - self._started + 999_999) // 1_000_000
        return max(0, self._budget.max_elapsed_ms - elapsed)

    def reserve(self, *, policy):
        """Return a permit, or None if terminal/exhausted. Never reuse a model."""
        if not isinstance(policy, ModelPolicy):
            raise ValueError("Trusted current policy required")
        with self._lock:
            if self._active is not None:
                raise RuntimeError("Attempt already active")
            if self._status != "ready":
                return None
            # Never relax initial privacy, even if the caller supplies a less
            # restrictive current classification or broader permissions.
            if (self._policy.data_class != "public" and policy.data_class == "public"
                    or not self._policy.allow_remote and policy.allow_remote):
                self._status = "policy_changed"
                return None
            current = self._selector.select_llm(self._query, policy=policy,
                                                input_tokens=self._input, output_tokens=self._output)
            eligible = ((current.selected_id,) + current.alternatives
                        if current.selected_id is not None else ())
            remaining = self._remaining_ms()
            tokens = self._input + self._output
            if (len(self._attempted) >= self._budget.max_attempts or not remaining
                    or self._reserved_tokens + tokens > self._budget.max_total_tokens):
                self._status = "budget_exhausted"
                return None
            for model in self._ordered:
                if model in self._attempted or model not in eligible:
                    continue
                tariff = self._tariffs.get(model)
                # Missing price information is not treated as free.
                if tariff is None:
                    continue
                cost = tariff.upper_cost(self._input, self._output)
                if self._reserved_cost + cost > self._budget.max_cost_microusd:
                    continue
                permit = AttemptPermit(len(self._attempted) + 1, model, self._input, self._output,
                                       cost, min(tariff.timeout_ms, remaining))
                self._attempted.append(model)
                self._reserved_cost += cost
                self._reserved_tokens += tokens
                self._active = permit
                self._status = "active"
                return permit
            self._status = "no_affordable_eligible_model"
            return None

    def finish(self, permit, outcome):
        """Settle once; no refunds or retries for ambiguous provider failures."""
        if not isinstance(outcome, str) or outcome not in RETRYABLE | TERMINAL:
            raise ValueError("Invalid attempt outcome")
        with self._lock:
            if self._active is None or permit is not self._active:
                raise RuntimeError("Invalid or already settled permit")
            self._active = None
            if not self._remaining_ms():
                self._status = "deadline_exceeded"
            else:
                self._status = "ready" if outcome in RETRYABLE else outcome

    def snapshot(self):
        with self._lock:
            return {"status": self._status, "attempts": len(self._attempted),
                    "reserved_cost_microusd": self._reserved_cost,
                    "reserved_tokens": self._reserved_tokens,
                    "remaining_ms": self._remaining_ms()}
