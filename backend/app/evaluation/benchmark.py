"""Benchmark runner.

Reuses the existing routers (``BaseRouter.decide``) directly — no routing logic
is duplicated here. The runner records a per-query result for every query,
including failed classifications, then computes aggregate metrics.
"""

import asyncio
import time

from app.evaluation.dataset import QueryRecord
from app.evaluation.metrics import compute_metrics
from app.evaluation.schemas import BenchmarkConfig, BenchmarkReport, QueryResult
from app.llm.exceptions import ProviderError, failure_category
from app.services.routing.base import BaseRouter
from app.services.routing.exceptions import InvalidClassificationError, RoutingError


def _error_category(exc: RoutingError) -> str:
    """Map a routing failure to a sanitized category label.

    Reuses the provider-level :func:`failure_category` (``rate_limit``,
    ``timeout``, ``auth``, ...) by inspecting the chained cause. Never returns
    upstream text or credentials.
    """
    if isinstance(exc, InvalidClassificationError):
        return "invalid_classification"
    cause = exc.__cause__
    if isinstance(cause, ProviderError):
        return failure_category(cause)
    return "routing_error"


async def _route_one(router: BaseRouter, record: QueryRecord, strategy: str) -> QueryResult:
    start = time.perf_counter()
    try:
        decision = await router.decide(record.text)
    except RoutingError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        return QueryResult(
            query_id=record.id,
            expected=record.expected,
            predicted=None,
            correct=False,
            error=True,
            error_category=_error_category(exc),
            difficulty=record.difficulty,
            category=record.category,
            strategy=strategy,
            latency_ms=round(latency_ms, 3),
            used_keyword_fallback=False,
        )

    latency_ms = (time.perf_counter() - start) * 1000
    return QueryResult(
        query_id=record.id,
        expected=record.expected,
        predicted=decision.agent,
        correct=decision.agent == record.expected,
        error=False,
        difficulty=record.difficulty,
        category=record.category,
        strategy=strategy,
        provider=decision.provider,
        model=decision.model,
        latency_ms=round(latency_ms, 3),
        input_tokens=decision.input_tokens,
        output_tokens=decision.output_tokens,
        total_tokens=decision.total_tokens,
        used_keyword_fallback=decision.used_keyword_fallback,
    )


async def run_benchmark(
    router: BaseRouter,
    records: list[QueryRecord],
    config: BenchmarkConfig,
    request_delay: float = 0.0,
) -> BenchmarkReport:
    """Run the router over the records and return a full report.

    Queries are executed sequentially. ``request_delay`` (seconds) paces the
    requests to respect provider rate limits; it only inserts a wait between
    requests and never retries a failed request.
    """
    results: list[QueryResult] = []
    for index, record in enumerate(records):
        if request_delay > 0 and index > 0:
            await asyncio.sleep(request_delay)
        results.append(await _route_one(router, record, config.strategy))
    metrics = compute_metrics(results)
    return BenchmarkReport(config=config, metrics=metrics, results=results)
