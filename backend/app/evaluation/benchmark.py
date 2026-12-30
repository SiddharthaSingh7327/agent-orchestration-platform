"""Benchmark runner.

Reuses the existing routers (``BaseRouter.decide``) directly — no routing logic
is duplicated here. The runner records a per-query result for every query,
including failed classifications, then computes aggregate metrics.
"""

import time

from app.evaluation.dataset import QueryRecord
from app.evaluation.metrics import compute_metrics
from app.evaluation.schemas import BenchmarkConfig, BenchmarkReport, QueryResult
from app.services.routing.base import BaseRouter
from app.services.routing.exceptions import RoutingError


async def _route_one(router: BaseRouter, record: QueryRecord, strategy: str) -> QueryResult:
    start = time.perf_counter()
    try:
        decision = await router.decide(record.text)
    except RoutingError:
        latency_ms = (time.perf_counter() - start) * 1000
        return QueryResult(
            query_id=record.id,
            expected=record.expected,
            predicted=None,
            correct=False,
            error=True,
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
) -> BenchmarkReport:
    """Run the router over the records and return a full report."""
    results = [await _route_one(router, record, config.strategy) for record in records]
    metrics = compute_metrics(results)
    return BenchmarkReport(config=config, metrics=metrics, results=results)
