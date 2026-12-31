"""Metric calculations for routing benchmarks.

Failed classifications (``predicted is None``) count against accuracy and as
false negatives for the true class, so they are never silently excluded.
"""

import math
import statistics

from app.evaluation.schemas import BenchmarkMetrics, ClassMetrics, QueryResult
from app.services.router import RAG_AGENT, SEARCH_AGENT, SQL_AGENT

CLASSES = [RAG_AGENT, SEARCH_AGENT, SQL_AGENT]
_NONE_LABEL = "none"


def _percentile(values: list[float], fraction: float) -> float:
    """Linear-interpolation percentile (fraction in [0, 1])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * fraction
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    return ordered[low] * (high - rank) + ordered[high] * (rank - low)


def _sum_optional(results: list[QueryResult], attr: str) -> int | None:
    values = [getattr(r, attr) for r in results if getattr(r, attr) is not None]
    return int(sum(values)) if values else None


def compute_metrics(results: list[QueryResult]) -> BenchmarkMetrics:
    """Compute aggregate metrics from per-query results."""
    total = len(results)
    correct = sum(1 for r in results if r.correct)
    errors = sum(1 for r in results if r.error)

    accuracy = correct / total if total else 0.0
    error_rate = errors / total if total else 0.0

    # Confusion matrix: rows = expected class, cols = predicted (+ "none").
    labels = [*CLASSES, _NONE_LABEL]
    confusion: dict[str, dict[str, int]] = {
        expected: {label: 0 for label in labels} for expected in CLASSES
    }
    for r in results:
        predicted = r.predicted if r.predicted in CLASSES else _NONE_LABEL
        if r.expected in confusion:
            confusion[r.expected][predicted] += 1

    per_class: dict[str, ClassMetrics] = {}
    f1_scores: list[float] = []
    for cls in CLASSES:
        tp = sum(1 for r in results if r.predicted == cls and r.expected == cls)
        fp = sum(1 for r in results if r.predicted == cls and r.expected != cls)
        fn = sum(1 for r in results if r.expected == cls and r.predicted != cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        support = sum(1 for r in results if r.expected == cls)
        per_class[cls] = ClassMetrics(
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            support=support,
        )
        f1_scores.append(f1)

    macro_f1 = round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0

    # Latency over all attempts and over successful requests separately: fast
    # failures (e.g. rate-limit rejections) otherwise skew the latency signal.
    latencies = [r.latency_ms for r in results]
    latency_mean = round(statistics.fmean(latencies), 3) if latencies else 0.0
    latency_median = round(statistics.median(latencies), 3) if latencies else 0.0
    latency_p95 = round(_percentile(latencies, 0.95), 3)

    success_latencies = [r.latency_ms for r in results if not r.error]
    latency_mean_ok = (
        round(statistics.fmean(success_latencies), 3) if success_latencies else 0.0
    )
    latency_median_ok = (
        round(statistics.median(success_latencies), 3) if success_latencies else 0.0
    )
    latency_p95_ok = round(_percentile(success_latencies, 0.95), 3)

    costs = [r.cost_usd for r in results if r.cost_usd is not None]
    total_cost = round(sum(costs), 6) if costs else None

    # Token totals are partial unless every result reported usage.
    results_with_tokens = sum(1 for r in results if r.total_tokens is not None)
    token_totals_complete = total > 0 and results_with_tokens == total

    # Sanitized error breakdown by category.
    error_by_category: dict[str, int] = {}
    for r in results:
        if r.error:
            key = r.error_category or "unknown"
            error_by_category[key] = error_by_category.get(key, 0) + 1

    keyword_fallback_rate = (
        sum(1 for r in results if r.used_keyword_fallback) / total if total else 0.0
    )

    return BenchmarkMetrics(
        total=total,
        correct=correct,
        accuracy=round(accuracy, 4),
        error_rate=round(error_rate, 4),
        macro_f1=macro_f1,
        per_class=per_class,
        confusion_matrix=confusion,
        latency_ms_mean=latency_mean,
        latency_ms_median=latency_median,
        latency_ms_p95=latency_p95,
        latency_ms_mean_successful=latency_mean_ok,
        latency_ms_median_successful=latency_median_ok,
        latency_ms_p95_successful=latency_p95_ok,
        total_input_tokens=_sum_optional(results, "input_tokens"),
        total_output_tokens=_sum_optional(results, "output_tokens"),
        total_tokens=_sum_optional(results, "total_tokens"),
        token_totals_complete=token_totals_complete,
        results_with_tokens=results_with_tokens,
        total_cost_usd=total_cost,
        error_rate_by_category=dict(sorted(error_by_category.items())),
        keyword_fallback_rate=round(keyword_fallback_rate, 4),
        # Not observable at the routing layer (fallback is internal to the
        # provider chain and not surfaced via RoutingDecision).
        cross_provider_fallback_rate=None,
    )
