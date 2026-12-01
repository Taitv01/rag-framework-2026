"""Opt-in bounded hybrid retrieval with scope-preserving dense supplementation.

Primary ranking is never replaced. Evidence diagnostics are heuristics, not
confidence scores, answer validation or permission checks.
"""
from dataclasses import dataclass
import hashlib
import re
import unicodedata

from src.core.intelligent_router import MAX_K
from src.core.knowledge_domain_router import DomainPlan, KnowledgeDomainRouter


@dataclass(frozen=True)
class RetrievalDiagnostics:
    strategy: str
    primary_count: int
    fallback_count: int
    backend_calls: int
    returned_count: int
    unique_sources: int
    lexical_coverage: float
    underfilled: bool


@dataclass(frozen=True)
class RetrievalResult:
    plan: DomainPlan
    documents: tuple
    diagnostics: RetrievalDiagnostics


def _tokens(text):
    folded = "".join(ch for ch in unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
                     if unicodedata.category(ch) != "Mn")
    return set(re.findall(r"\w+", folded))


def _identity(doc):
    meta = doc.metadata
    # Namespace and logical key are required by the domain guard. Exact text
    # catches equivalent parent passages even if child IDs differ.
    return (meta["source_root"], meta["catalog_key"],
            hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest())


def _diagnostics(query, docs, k, strategy, primary_count, fallback_count, calls):
    terms = _tokens(query)
    evidence = set()
    sources = set()
    for doc in docs:
        evidence.update(_tokens(doc.page_content))
        sources.add((doc.metadata["source_root"], doc.metadata["catalog_key"]))
    coverage = len(terms & evidence) / len(terms) if terms else 0.0
    return RetrievalDiagnostics(strategy, primary_count, fallback_count, calls,
                                len(docs), len(sources), coverage, len(docs) < k)


class IntelligentRetrievalRouter(KnowledgeDomainRouter):
    """Use the existing adaptive hybrid pipeline, supplement only on underfill.

    At most two backend retrieval calls. Both use the same trusted scope.
    Backend errors or any scope violation propagate; no unfiltered retry.
    No model/weight switches beyond the bounded dense-only supplement.
    """

    def retrieve(self, query, *, allowed_catalogs, requested_catalogs=None, k=5):
        plan = self.plan(query, allowed_catalogs=allowed_catalogs,
                         requested_catalogs=requested_catalogs, k=k)
        if plan.intent.requires_review:
            return RetrievalResult(plan, (), _diagnostics(query, (), k, "review_required", 0, 0, 0))
        primary = self._retrieve_scoped(query, plan, k=k, use_hybrid=True)
        docs = list(primary)
        calls = 1
        added = 0
        strategy = "hybrid"
        if len(docs) < k:
            depth = min(MAX_K, max(k, plan.intent.retrieval.candidate_k))
            candidates = self._retrieve_scoped(query, plan, k=depth, use_hybrid=False)
            calls += 1
            strategy = "hybrid_dense_supplement"
            seen = {_identity(doc) for doc in docs}
            for doc in candidates:
                key = _identity(doc)
                if key not in seen:
                    docs.append(doc)
                    seen.add(key)
                    added += 1
                if len(docs) == k:
                    break
        result = tuple(docs)
        return RetrievalResult(plan, result, _diagnostics(
            query, result, k, strategy, len(primary), added, calls))
