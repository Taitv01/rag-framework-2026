"""Opt-in single-slot lexical coverage safeguard.

Strong relative BM25 evidence is a heuristic, not calibrated relevance.
Never increase k, override explicit channel weights, or bypass filtering.
"""
import math


def protected_lexical_document(ranked, k):
    """Return the unique positive lexical leader only if clearly separated."""
    if k < 2 or not ranked:
        return None
    document, score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if not (math.isfinite(score) and math.isfinite(second)):
        return None
    if score <= 0 or score <= max(0.0, second) * 1.25:
        return None
    return document
