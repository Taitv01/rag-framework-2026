"""Harness regression without loading the real model."""
from copy import deepcopy
from pathlib import Path

from langchain_core.documents import Document

from scripts.benchmark_real_concurrency import (
    CountedModel, LEVELS, MODES, clear_queries, gate, run_level,
)
from scripts.compare_operations_challenge import validate_fixture
from src.core.embeddings import QueryCachedEmbeddings
from tests.fakes import HashEmbeddings

FIXTURE = Path(__file__).resolve().parents[1] / "evals/operations_vi"


def test_cold_warm_call_accounting_and_gate():
    cases = validate_fixture(FIXTURE)
    by_question = {c.question: c for c in cases}
    sources = {p.stem for p in (FIXTURE / "corpus").glob("*.md")}
    counter = CountedModel(HashEmbeddings())
    wrapper = QueryCachedEmbeddings(counter)

    def retrieve(question, k):
        wrapper.embed_query(question)
        return [Document(page_content=(FIXTURE / "corpus" / (source + ".md")).read_text(
            encoding="utf-8"), metadata={"source": source})
            for source in by_question[question].sources][:k]

    levels = []
    for workers in LEVELS:
        clear_queries(wrapper)
        cold = run_level(retrieve, cases, workers, counter, sources)
        warm = run_level(retrieve, cases, workers, counter, sources)
        assert cold["model_query_calls"] == len(cases)
        assert warm["model_query_calls"] == 0
        assert cold["quality"]["configs"]["hybrid"]["summary"]["recall_at_k"] == 1
        levels.append({"workers": workers, "cold": cold, "warm": warm})
    rows = {mode: {"levels": deepcopy(levels)} for mode in MODES}
    assert gate(rows, cases)["passed"]
    rows["guarded"]["levels"][1]["cold"]["model_query_calls"] = 0
    assert not gate(rows, cases)["passed"]


def test_exceptions_and_invalid_sources():
    cases = validate_fixture(FIXTURE)
    counter = CountedModel(HashEmbeddings())

    def retrieve(question, k):
        counter.embed_query(question)
        if question == cases[0].question:
            raise RuntimeError("injected")
        return [Document(page_content="wrong", metadata={"source": "unknown"})]

    row = run_level(retrieve, cases, 4, counter, {"valid"})
    assert row["invalid_results"] == len(cases)
    assert row["quality"]["configs"]["hybrid"]["summary"]["errors"] == 1
    assert row["quality"]["configs"]["hybrid"]["cases"][0]["error"] == "RuntimeError"
