"""Read-only, opt-in catalog routing with explicit trusted access scope.

Catalog registration and allowed IDs must originate from the authenticated
server, not query text, an LLM, or user-supplied metadata. Hints never grant
access. This is an application boundary, not database row-level security.
"""
from dataclasses import dataclass
import re
from types import MappingProxyType

from src.core.intelligent_router import DOMAIN_TERMS, IntentPlan, classify_intent


MAX_CATALOGS = 64


@dataclass(frozen=True)
class CatalogRoute:
    route_id: str
    catalog_id: str
    domains: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.route_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.route_id):
            raise ValueError("Invalid route ID")
        if not isinstance(self.catalog_id, str) or not re.fullmatch(r"[0-9a-f]{32}", self.catalog_id):
            raise ValueError("Invalid catalog ID")
        if not isinstance(self.domains, tuple) or any(
                not isinstance(d, str) or d not in DOMAIN_TERMS for d in self.domains):
            raise ValueError("Invalid route domains")
        if len(set(self.domains)) != len(self.domains):
            raise ValueError("Duplicate route domain")

    @property
    def namespace(self):
        return "knowledge-v2:" + self.catalog_id


@dataclass(frozen=True)
class DomainPlan:
    intent: IntentPlan
    selected: tuple[str, ...]
    preferred: tuple[str, ...]
    strategy: str
    requested_k: int


@dataclass(frozen=True)
class RoutedResult:
    plan: DomainPlan
    documents: tuple


def _ids(values):
    if not isinstance(values, (list, tuple, set, frozenset)) or len(values) > MAX_CATALOGS:
        raise ValueError("Invalid catalog scope")
    if any(not isinstance(v, str) for v in values):
        raise ValueError("Invalid catalog scope")
    return frozenset(values)


class KnowledgeDomainRouter:
    """Route over one trusted, shared journaled AdvancedRAG index.

    All allowed catalogs participate by default. Explicit requested IDs may
    narrow the trusted scope, never widen it. Unknown or ambiguous semantic
    hints fall back to the full allowed scope. No unfiltered retrieval.
    """

    def __init__(self, rag, routes):
        if (getattr(rag, "_journal", None) is None
                or rag.vector_store.config.provider != "qdrant"
                or not rag.use_hybrid
                or rag._card_store is not None or rag._graph is not None
                or rag._contextual_chunker is not None or rag._metadata_enhancer is not None):
            raise ValueError("Requires journaled Qdrant hybrid index without optional derivatives")
        if not isinstance(routes, (list, tuple)) or not 1 <= len(routes) <= MAX_CATALOGS:
            raise ValueError("Invalid catalog registry")
        if any(not isinstance(route, CatalogRoute) for route in routes):
            raise ValueError("Invalid catalog registry entry")
        if (len({r.route_id for r in routes}) != len(routes)
                or len({r.catalog_id for r in routes}) != len(routes)):
            raise ValueError("Duplicate catalog registry identity")
        self._rag = rag
        self._routes = MappingProxyType({route.route_id: route for route in routes})

    def plan(self, query, *, allowed_catalogs, requested_catalogs=None, k=5):
        intent = classify_intent(query, k=k)
        allowed = _ids(allowed_catalogs)
        if not allowed or not allowed <= self._routes.keys():
            raise PermissionError("Catalog scope denied")
        scope = allowed
        if requested_catalogs is not None:
            requested = _ids(requested_catalogs)
            if not requested or not requested <= allowed:
                raise PermissionError("Catalog scope denied")
            scope = requested
        hints = intent.domain_hints
        def rank(route_id):
            domains = self._routes[route_id].domains
            return (-sum(d in domains for d in hints), route_id)
        ordered = tuple(sorted(scope, key=rank))
        preferred = tuple(route_id for route_id in ordered
                          if any(d in self._routes[route_id].domains for d in hints))
        strategy = ("review_required" if intent.requires_review else
                    "explicit_scope" if requested_catalogs is not None else
                    "authorized_broad")
        return DomainPlan(intent, ordered, preferred, strategy, k)

    def retrieve(self, query, *, allowed_catalogs, requested_catalogs=None, k=5):
        plan = self.plan(query, allowed_catalogs=allowed_catalogs,
                         requested_catalogs=requested_catalogs, k=k)
        if plan.intent.requires_review:
            return RoutedResult(plan, ())
        return RoutedResult(plan, self._retrieve_scoped(query, plan, k=k, use_hybrid=True))

    def _retrieve_scoped(self, query, plan, *, k, use_hybrid):
        """Internal helper: only accept plans freshly made by the trusted router."""
        namespaces = tuple(self._routes[route_id].namespace for route_id in plan.selected)
        if not namespaces or plan.intent.requires_review or type(k) is not int or not 1 <= k <= 50:
            raise ValueError("Invalid internal retrieval plan")
        docs = tuple(self._rag.retrieve(query, k=k, use_hybrid=use_hybrid, use_reranking=False,
                                        filter={"source_root": list(namespaces)}))
        # Fail closed on any unexpected returned passage; never return a partial
        # response after detecting a scope breach. The backend itself is trusted.
        if len(docs) > k or any(
                (doc.metadata or {}).get("source_root") not in namespaces
                or not isinstance((doc.metadata or {}).get("catalog_key"), str)
                or not (doc.metadata or {}).get("catalog_key")
                for doc in docs):
            raise RuntimeError("Catalog retrieval scope violation")
        return docs
