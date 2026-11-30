"""Bounded, deterministic candidate planning. No LLM or external calls.

An opt-in experiment, not a calibrated confidence estimator. The requested
final k is never changed. Both dense and sparse retrieval remain active.
"""
from dataclasses import dataclass
import math
import re
import unicodedata


@dataclass(frozen=True)
class HybridPlan:
    route: str
    candidate_k: int
    bm25_weight: float
    vector_weight: float


def plan_hybrid(query, k, bm25_weight=0.3, vector_weight=0.7):
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not all(math.isfinite(w) and w >= 0 for w in (bm25_weight, vector_weight)):
        raise ValueError("Invalid hybrid weights")
    # Custom weights are an explicit policy: do not override them.
    if (bm25_weight, vector_weight) != (0.3, 0.7):
        return HybridPlan("custom", 2 * k, bm25_weight, vector_weight)
    folded = "".join(ch for ch in unicodedata.normalize(
        "NFD", query.casefold().replace("đ", "d")) if unicodedata.category(ch) != "Mn")
    tokens = re.findall(r"\w+", folded)
    # Comparison/multi-part queries need broader candidate coverage. A
    # quoted phrase or a structured identifier is a lexical signal, not proof.
    complex_query = len(tokens) >= 16 or bool(re.search(
        r"\b(?:so sanh|khac nhau|giong nhau|dong thoi|ca hai|compare|difference|versus)\b", folded
    )) or query.count("?") > 1
    exact = bool(re.search(r'["“][^"”\n]+["”]', query)) or bool(re.search(
        r"\b(?:[a-z]{1,12}[-_]\d+[a-z0-9_-]*|[a-z]{2,12}\d{2,}[a-z0-9]*)\b", folded
    ))
    if complex_query:
        return HybridPlan("broad", 3 * k, 0.3, 0.7)
    if exact:
        return HybridPlan("lexical", 2 * k, 0.4, 0.6)
    if 1 <= len(tokens) <= 3:
        return HybridPlan("short", max(k, (3 * k + 1) // 2), 0.3, 0.7)
    return HybridPlan("balanced", 2 * k, 0.3, 0.7)
