"""Tests for benchmark metric calculations."""

from app.evaluation.metrics import _percentile, compute_metrics
from app.evaluation.schemas import QueryResult


def _result(
    expected: str,
    predicted: str | None,
    latency: float = 1.0,
    *,
    fallback: bool = False,
    tokens: int | None = None,
) -> QueryResult:
    return QueryResult(
        query_id=f"{expected}-{predicted}-{latency}",
        expected=expected,
        predicted=predicted,
        correct=(predicted == expected),
        error=(predicted is None),
        difficulty="easy",
        category="straightforward",
        strategy="keyword",
        latency_ms=latency,
        input_tokens=tokens,
        output_tokens=tokens,
        total_tokens=tokens,
        used_keyword_fallback=fallback,
    )


def test_accuracy_counts_failures_in_denominator() -> None:
    results = [
        _result("rag", "rag"),
        _result("sql", "sql"),
        _result("search", None),  # failed classification
        _result("rag", "sql"),  # wrong
    ]
    m = compute_metrics(results)
    assert m.total == 4
    assert m.correct == 2
    assert m.accuracy == 0.5  # failures count against accuracy
    assert m.error_rate == 0.25


def test_per_class_precision_recall_f1() -> None:
    # rag: tp=1, fp=1 (sql->rag), fn=0 -> P=.5 R=1 F1=.667
    results = [
        _result("rag", "rag"),
        _result("sql", "rag"),
        _result("search", "search"),
    ]
    m = compute_metrics(results)
    assert m.per_class["rag"].precision == 0.5
    assert m.per_class["rag"].recall == 1.0
    assert round(m.per_class["rag"].f1, 3) == 0.667
    assert m.per_class["search"].precision == 1.0


def test_confusion_matrix_includes_none_column() -> None:
    results = [_result("rag", None), _result("sql", "sql")]
    m = compute_metrics(results)
    assert m.confusion_matrix["rag"]["none"] == 1
    assert m.confusion_matrix["sql"]["sql"] == 1


def test_latency_statistics() -> None:
    results = [
        _result("rag", "rag", latency=10.0),
        _result("rag", "rag", latency=20.0),
        _result("rag", "rag", latency=30.0),
        _result("rag", "rag", latency=40.0),
    ]
    m = compute_metrics(results)
    assert m.latency_ms_mean == 25.0
    assert m.latency_ms_median == 25.0
    assert 30.0 <= m.latency_ms_p95 <= 40.0


def test_token_and_fallback_aggregation() -> None:
    results = [
        _result("rag", "rag", tokens=5, fallback=True),
        _result("sql", "sql", tokens=5, fallback=False),
    ]
    m = compute_metrics(results)
    assert m.total_tokens == 10
    assert m.keyword_fallback_rate == 0.5
    assert m.cross_provider_fallback_rate is None


def test_tokens_none_when_unavailable() -> None:
    m = compute_metrics([_result("rag", "rag")])
    assert m.total_tokens is None
    assert m.total_cost_usd is None


def test_percentile_helper() -> None:
    assert _percentile([], 0.95) == 0.0
    assert _percentile([5.0], 0.95) == 5.0
    assert _percentile([0.0, 10.0], 0.5) == 5.0


def test_latency_reported_for_successes_and_all_attempts() -> None:
    results = [
        _result("rag", "rag", latency=1000.0),
        _result("sql", "sql", latency=2000.0),
        _result("search", None, latency=50.0),  # fast failure
    ]
    m = compute_metrics(results)
    assert m.latency_ms_mean == round((1000.0 + 2000.0 + 50.0) / 3, 3)
    assert m.latency_ms_mean_successful == 1500.0
    assert m.latency_ms_median_successful == 1500.0


def test_token_totals_flagged_partial_when_some_missing() -> None:
    results = [
        _result("rag", "rag", tokens=10),
        _result("sql", None),  # error: no tokens
    ]
    m = compute_metrics(results)
    assert m.total_tokens == 10
    assert m.results_with_tokens == 1
    assert m.token_totals_complete is False


def test_error_categories_are_counted() -> None:
    failed = _result("rag", None)
    failed = failed.model_copy(update={"error_category": "rate_limit"})
    invalid = _result("sql", None)
    invalid = invalid.model_copy(update={"error_category": "invalid_classification"})
    ok = _result("search", "search")
    m = compute_metrics([failed, invalid, ok])
    assert m.error_rate_by_category == {
        "invalid_classification": 1,
        "rate_limit": 1,
    }
