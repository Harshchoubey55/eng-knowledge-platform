from ekp.evaluation.regression import compare


def test_quality_drop_beyond_tolerance_is_a_regression():
    _, reg = compare({"recall": 0.95, "mrr": 0.90}, {"recall": 0.92, "mrr": 0.89})
    assert [d.metric for d in reg] == ["recall"]


def test_counts_where_lower_is_better():
    base = {"leaks": 0, "failures": 3, "failures_by_attribution": {"agent": 2, "data": 1}}
    _, reg = compare(base, {"leaks": 0, "failures": 2, "failures_by_attribution": {"agent": 1, "data": 1}})
    assert reg == [], "fewer failures is an improvement"
    _, reg = compare(base, {"leaks": 1, "failures": 3, "failures_by_attribution": {"agent": 3, "data": 0}})
    assert {d.metric for d in reg} == {"leaks", "failures_by_attribution.agent"}


def test_latency_and_counts_not_gated():
    deltas, reg = compare({"latency_ms_p50": 4.0, "n_questions": 46, "mean_tool_calls": 3.0},
                          {"latency_ms_p50": 40.0, "n_questions": 40, "mean_tool_calls": 1.0})
    assert deltas == [] and reg == []


def test_missing_metric_is_a_regression_unless_it_is_a_count():
    _, reg = compare({"recall": 0.9, "faithfulness": 1.0, "failures_by_attribution": {"agent": 2}},
                     {"recall": 0.9, "faithfulness": None, "failures_by_attribution": {}})
    assert [d.metric for d in reg] == ["faithfulness"]
