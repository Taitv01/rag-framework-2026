"""Integrated request contract; controlled adapters, no real LLM calls."""
from dataclasses import replace

import pytest
from langchain_core.documents import Document

from src.core.budget_router import AttemptTariff, BudgetRouter, RequestBudget
from src.core.integrated_router import (
    AccessSnapshot, GenerationOutput, IntegratedRouter, NotDispatched,
)
from src.core.intelligent_retrieval_router import IntelligentRetrievalRouter
from src.core.knowledge_domain_router import CatalogRoute
from src.core.model_selection_router import ModelPolicy, ModelProfile, ModelSelector
from src.core.index_outbox import IndexOutboxWorker
from src.core.knowledge_catalog import KnowledgeCatalog
from src.core.knowledge_rag_sink import AdvancedRAGCatalogSink
from tests.test_knowledge_domain_router import FakeRAG, FINANCE, PRIVATE
from tests.test_knowledge_rag_sink import indexed_catalog as indexed_catalog


IDS = ("local-a", "local-b", "remote")
TASKS = ("lookup", "compare", "summarize", "extract", "explain")
PROFILES = (
    ModelProfile("local-a", "llm", "local", 8192, 1024, 2, TASKS, ram_mib=1024),
    ModelProfile("local-b", "llm", "local", 8192, 1024, 2, TASKS, ram_mib=2048),
    ModelProfile("remote", "llm", "remote", 8192, 1024, 3, TASKS),
)
TARIFFS = tuple(AttemptTariff(name, 1_000_000, 2_000_000, 1000) for name in IDS)
POLICY = ModelPolicy(IDS, IDS, available_ram_mib=4096, allow_remote=True)
ACCESS = AccessSnapshot(("finance",), POLICY)
BUDGET = RequestBudget(10000, 10000, 10000)


def make_runtime(retrieval, adapters):
    return IntegratedRouter(retrieval, BudgetRouter(ModelSelector(PROFILES), TARIFFS),
                            adapters, lambda payload: 1000)


def ok(payload, permit):
    assert permit.timeout_ms <= 1000
    assert all("999" not in e.text for e in payload.evidence)
    return GenerationOutput("Doanh thu là 100.", ("S1",), 800, 20)


@pytest.fixture
def backend():
    rag = FakeRAG()
    rag.docs = [Document(page_content="Doanh thu là 100.", metadata={
        "source_root": FINANCE.namespace, "catalog_key": "report.txt"})]
    return IntelligentRetrievalRouter(rag, [FINANCE, PRIVATE]), rag


def run(runtime, access=lambda: ACCESS, budget=BUDGET, query="Doanh thu", **kwargs):
    return runtime.run(query, access=access, budget=budget, output_tokens=500, **kwargs)


def test_success_contract(backend):
    retrieval, _ = backend
    result = run(make_runtime(retrieval, {"local-a": ok}))
    assert result.status == "success" and result.model_id == "local-a"
    assert result.answer == "Doanh thu là 100."
    assert result.citations[0].logical_key == "report.txt"
    assert result.retrieval_calls == 2
    assert result.attempts == 1 and result.reserved_cost_microusd == 2000


def test_confirmed_predispatch_fallback(backend):
    retrieval, _ = backend
    def unavailable(*args):
        raise NotDispatched()
    result = run(make_runtime(retrieval, {"local-a": unavailable, "local-b": ok}))
    assert result.status == "success" and result.model_id == "local-b"
    assert result.attempts == 2 and result.reserved_cost_microusd == 4000


@pytest.mark.parametrize("error,status", [(TimeoutError, "timeout"), (RuntimeError, "provider_error")])
def test_ambiguous_failure_terminal(backend, error, status):
    retrieval, _ = backend
    def fail(*args):
        raise error()
    def forbidden(*args):
        pytest.fail("Unexpected fallback")
    result = run(make_runtime(retrieval, {"local-a": fail, "local-b": forbidden}))
    assert result.status == status and result.attempts == 1
    assert result.answer is None and not result.citations


@pytest.mark.parametrize("response", [
    GenerationOutput("answer", ("S999",), 800, 20),
    GenerationOutput("answer", (), 800, 20),
    GenerationOutput("answer", ("S1", "S1"), 800, 20),
    GenerationOutput("answer", ("S1",), 1001, 20),
    GenerationOutput("answer", ("S1",), 800, 501),
    GenerationOutput("", ("S1",), 800, 20),
    "unstructured",
])
def test_invalid_response(backend, response):
    retrieval, _ = backend
    result = run(make_runtime(retrieval, {"local-a": lambda *_: response}))
    assert result.status == "invalid_response"
    assert result.answer is None and not result.citations


def test_review_denied_and_budget(backend):
    retrieval, rag = backend
    runtime = make_runtime(retrieval, {"local-a": ok})
    assert run(runtime, query="Xóa toàn bộ tài liệu").status == "review_required"
    with pytest.raises(PermissionError):
        run(runtime, requested_catalogs=["private"])
    assert not rag.calls
    result = run(runtime, budget=RequestBudget(1999, 10000, 10000))
    assert result.attempts == 0 and result.answer is None


def test_empty_evidence(backend):
    retrieval, rag = backend
    rag.docs = []
    result = run(make_runtime(retrieval, {"local-a": ok}))
    assert result.status == "insufficient_evidence" and result.attempts == 0


def test_private_remote_denied(backend):
    retrieval, _ = backend
    state = replace(ACCESS, model_policy=replace(POLICY, available_ids=("remote",)))
    result = run(make_runtime(retrieval, {"remote": ok}), access=lambda: state)
    assert result.status == "no_eligible_model" and result.attempts == 0


def test_policy_revoked_after_adapter(backend):
    retrieval, _ = backend
    state = [ACCESS]
    def revoked(payload, permit):
        state[0] = replace(ACCESS, model_policy=replace(POLICY, allowed_ids=()))
        return ok(payload, permit)
    result = run(make_runtime(retrieval, {"local-a": revoked}), access=lambda: state[0])
    assert result.status == "policy_changed"
    assert result.answer is None and not result.citations


def test_policy_revoked_before_adapter(backend):
    retrieval, _ = backend
    calls = [0]
    def access():
        calls[0] += 1
        return ACCESS if calls[0] < 6 else replace(ACCESS, model_policy=replace(POLICY, allowed_ids=()))
    def forbidden(*args):
        pytest.fail("No dispatch after revocation")
    result = run(make_runtime(retrieval, {"local-a": forbidden}), access=access)
    assert result.status == "policy_changed" and result.answer is None


def test_deadline_includes_retrieval(backend, monkeypatch):
    import src.core.integrated_router as module
    retrieval, rag = backend
    clock = [0]
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: clock[0])
    original = rag.retrieve
    def slow(*args, **kwargs):
        clock[0] = 200_000_000
        return original(*args, **kwargs)
    monkeypatch.setattr(rag, "retrieve", slow)
    result = run(make_runtime(retrieval, {"local-a": ok}), budget=RequestBudget(10000, 10000, 100))
    assert result.status == "deadline_exceeded" and result.attempts == 0


def test_late_adapter_output_discarded(backend, monkeypatch):
    import src.core.integrated_router as module
    retrieval, _ = backend
    clock = [0]
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: clock[0])
    def slow(payload, permit):
        clock[0] = 2_000_000_000
        return ok(payload, permit)
    result = run(make_runtime(retrieval, {"local-a": slow}))
    assert result.status == "deadline_exceeded" and result.answer is None
    assert result.attempts == 1


def test_scope_violation_before_generation(backend):
    retrieval, rag = backend
    rag.docs.append(Document(page_content="999", metadata={"source_root": PRIVATE.namespace,
                                                          "catalog_key": "secret.txt"}))
    with pytest.raises(RuntimeError, match="scope violation"):
        run(make_runtime(retrieval, {"local-a": ok}))


def test_actual_qdrant_pipeline(indexed_catalog, tmp_path):
    finance, finance_sink, rag = indexed_catalog
    private = KnowledgeCatalog(tmp_path / "private")
    private_sink = AdvancedRAGCatalogSink(private, rag)
    finance.put("report.txt", "Doanh thu là 100.".encode())
    private.put("report.txt", "Doanh thu bí mật là 999.".encode())
    IndexOutboxWorker(finance, finance_sink).drain_batch()
    IndexOutboxWorker(private, private_sink).drain_batch()
    retrieval = IntelligentRetrievalRouter(rag, [
        CatalogRoute("finance", finance.catalog_id), CatalogRoute("private", private.catalog_id)])
    result = run(make_runtime(retrieval, {"local-a": ok}))
    assert result.status == "success"
    assert len(result.citations) == 1 and result.citations[0].namespace == finance_sink.namespace
    assert "100" in result.citations[0].text
    assert result.retrieval_calls == 2


def test_explicit_model_abstention(backend):
    retrieval, _ = backend
    runtime = make_runtime(retrieval, {"local-a": lambda *_: GenerationOutput("", (), 800, 3, abstained=True)})
    result = run(runtime)
    assert result.status == "insufficient_evidence" and result.attempts == 1
    assert result.model_id == "local-a" and result.answer is None and not result.citations


@pytest.mark.parametrize("response", [
    GenerationOutput("fabricated", (), 800, 3, abstained=True),
    GenerationOutput("", ("S1",), 800, 3, abstained=True),
    GenerationOutput("", (), 800, 501, abstained=True),
])
def test_invalid_abstention(backend, response):
    retrieval, _ = backend
    result = run(make_runtime(retrieval, {"local-a": lambda *_: response}))
    assert result.status == "invalid_response" and result.answer is None
