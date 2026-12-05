"""Advisory model selection from trusted deployment profiles.

No model loading, network calls, credentials, or implicit embedding changes.
The caller must authenticate policy inputs and enforce them at execution.
"""
from dataclasses import dataclass
import re
from types import MappingProxyType

from src.core.intelligent_router import classify_intent


TASKS = frozenset(("lookup", "compare", "summarize", "extract", "explain"))
DATA_CLASSES = frozenset(("public", "internal", "restricted"))
MAX_MODELS = 64


def _integer(value, low, high, field):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid " + field)


def _identifier(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:/@-]{0,127}", value):
        raise ValueError("Invalid " + field)


def _ids(values):
    if not isinstance(values, (tuple, list, set, frozenset)) or len(values) > MAX_MODELS:
        raise ValueError("Invalid model allowlist")
    for value in values:
        _identifier(value, "model ID")
    return frozenset(values)


@dataclass(frozen=True)
class ModelProfile:
    profile_id: str
    kind: str
    location: str
    context_tokens: int
    max_output_tokens: int
    quality_tier: int
    tasks: tuple[str, ...] = ()
    ram_mib: int = 0
    vram_mib: int = 0
    embedding_fingerprint: str | None = None

    def __post_init__(self):
        _identifier(self.profile_id, "profile ID")
        if self.kind not in ("llm", "embedding") or self.location not in ("local", "remote"):
            raise ValueError("Invalid model kind or location")
        _integer(self.context_tokens, 1, 10_000_000, "context tokens")
        _integer(self.max_output_tokens, 0, self.context_tokens, "output tokens")
        _integer(self.quality_tier, 1, 3, "quality tier")
        _integer(self.ram_mib, 0, 10_000_000, "RAM")
        _integer(self.vram_mib, 0, 10_000_000, "VRAM")
        if not isinstance(self.tasks, tuple) or any(
                not isinstance(t, str) or t not in TASKS for t in self.tasks):
            raise ValueError("Invalid model tasks")
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("Duplicate model tasks")
        if self.location == "local" and not self.ram_mib:
            raise ValueError("Local model requires RAM estimate")
        if self.location == "remote" and (self.ram_mib or self.vram_mib):
            raise ValueError("Remote model cannot declare local requirements")
        if self.kind == "embedding":
            if (self.tasks or self.max_output_tokens
                    or not isinstance(self.embedding_fingerprint, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", self.embedding_fingerprint)):
                raise ValueError("Invalid embedding profile")
        elif self.embedding_fingerprint is not None or not self.tasks or not self.max_output_tokens:
            raise ValueError("Invalid LLM profile")


@dataclass(frozen=True)
class ModelPolicy:
    allowed_ids: tuple[str, ...]
    available_ids: tuple[str, ...]
    data_class: str = "restricted"
    allow_remote: bool = False
    available_ram_mib: int = 0
    available_vram_mib: int = 0

    def __post_init__(self):
        if not isinstance(self.allowed_ids, tuple) or not isinstance(self.available_ids, tuple):
            raise ValueError("Model IDs must be immutable tuples")
        _ids(self.allowed_ids)
        _ids(self.available_ids)
        if self.data_class not in DATA_CLASSES or type(self.allow_remote) is not bool:
            raise ValueError("Invalid data policy")
        _integer(self.available_ram_mib, 0, 10_000_000, "available RAM")
        _integer(self.available_vram_mib, 0, 10_000_000, "available VRAM")


@dataclass(frozen=True)
class ModelSelection:
    status: str
    selected_id: str | None
    alternatives: tuple[str, ...]
    rejections: tuple[tuple[str, tuple[str, ...]], ...]
    required_tier: int


class ModelSelector:
    """Deterministic, fail-closed planner; no execution or live resource checks."""

    def __init__(self, profiles):
        if (not isinstance(profiles, (list, tuple)) or not 1 <= len(profiles) <= MAX_MODELS
                or any(not isinstance(p, ModelProfile) for p in profiles)):
            raise ValueError("Invalid model registry")
        if len({p.profile_id for p in profiles}) != len(profiles):
            raise ValueError("Duplicate model profile")
        self._profiles = MappingProxyType({p.profile_id: p for p in profiles})

    def _select(self, *, policy, kind, input_tokens, output_tokens, tier, task=None,
                embedding_fingerprint=None):
        if not isinstance(policy, ModelPolicy):
            raise ValueError("Trusted model policy required")
        allowed = _ids(policy.allowed_ids)
        available = _ids(policy.available_ids)
        if not (allowed | available) <= self._profiles.keys():
            raise ValueError("Unknown model in trusted policy")
        _integer(input_tokens, 1, 10_000_000, "input tokens")
        _integer(output_tokens, 0, 10_000_000, "requested output tokens")
        accepted, rejected = [], []
        # Do not disclose entries outside the authorized registry subset.
        for profile_id in sorted(allowed):
            p = self._profiles[profile_id]
            reasons = []
            if p.kind != kind:
                reasons.append("wrong_kind")
            if profile_id not in available:
                reasons.append("unavailable")
            if p.location == "remote" and (not policy.allow_remote or policy.data_class != "public"):
                reasons.append("remote_data_policy")
            if p.ram_mib > policy.available_ram_mib or p.vram_mib > policy.available_vram_mib:
                reasons.append("insufficient_resources")
            if input_tokens + output_tokens > p.context_tokens or output_tokens > p.max_output_tokens:
                reasons.append("context_or_output_limit")
            if p.quality_tier < tier:
                reasons.append("quality_tier")
            if kind == "llm" and task not in p.tasks:
                reasons.append("unsupported_task")
            if kind == "embedding" and p.embedding_fingerprint != embedding_fingerprint:
                reasons.append("embedding_identity_mismatch")
            if reasons:
                rejected.append((profile_id, tuple(reasons)))
            else:
                accepted.append(p)
        # Prefer local, then the smallest adequate quality tier/resource
        # estimate. These are operator estimates, not measured prices or SLAs.
        accepted.sort(key=lambda p: (p.location != "local", p.quality_tier,
                                     p.ram_mib + p.vram_mib, p.profile_id))
        ids = tuple(p.profile_id for p in accepted)
        return ModelSelection("selected" if ids else "no_eligible_model",
                              ids[0] if ids else None, ids[1:], tuple(rejected), tier)

    def select_llm(self, query, *, policy, input_tokens, output_tokens):
        intent = classify_intent(query)
        if not isinstance(policy, ModelPolicy):
            raise ValueError("Trusted model policy required")
        _integer(input_tokens, 1, 10_000_000, "input tokens")
        _integer(output_tokens, 1, 10_000_000, "requested output tokens")
        if intent.requires_review:
            return ModelSelection("review_required", None, (), (), 0)
        tier = 2 if intent.complexity == "complex" or intent.task == "summarize" else 1
        return self._select(policy=policy, kind="llm", input_tokens=input_tokens,
                            output_tokens=output_tokens, tier=tier, task=intent.task)

    def select_embedding(self, *, policy, input_tokens, index_fingerprint):
        # A matching dimension alone is insufficient: fingerprint must identify
        # the exact model revision, tokenizer, pooling, normalization and config.
        if not isinstance(index_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", index_fingerprint):
            raise ValueError("Index embedding identity required")
        return self._select(policy=policy, kind="embedding", input_tokens=input_tokens,
                            output_tokens=0, tier=1, embedding_fingerprint=index_fingerprint)
