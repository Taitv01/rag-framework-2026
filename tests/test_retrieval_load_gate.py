from copy import deepcopy

from scripts.benchmark_retrieval_load import LEVELS, MODES, ROUTES, evaluate_reports


def make_reports():
    reports = {}
    for mode in MODES:
        recall = 0.5 if not mode.endswith("_guarded") else 0.95
        reports[mode] = {"levels": [
            {"workers": n, "queries": 80, "invalid_results": 0,
             "target_recall_at_5": recall,
             "by_route": {route: {"queries": 20, "target_recall_at_5": recall} for route in ROUTES}}
            for n in LEVELS]}
    return reports


def test_original_failure_remains_visible_and_guarded_has_strict_gate():
    reports = make_reports()
    result = evaluate_reports(reports, 100000)
    assert not result["original_comparison_passed"] and result["passed"]
    bad = deepcopy(reports)
    bad["combined_guarded"]["levels"][0]["by_route"]["short"]["target_recall_at_5"] = 0.75
    assert not evaluate_reports(bad, 100000)["passed"]
    bad = deepcopy(reports)
    bad["legacy_guarded"]["levels"][0]["target_recall_at_5"] = 0.79
    assert not evaluate_reports(bad, 100000)["passed"]
    bad = deepcopy(reports)
    bad["legacy"]["levels"][0]["invalid_results"] = 1
    assert not evaluate_reports(bad, 100000)["passed"]
