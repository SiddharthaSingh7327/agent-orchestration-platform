"""Tests for benchmark execution (offline)."""

from datetime import datetime, timezone

import pytest

from app.evaluation.benchmark import run_benchmark
from app.evaluation.dataset import DATASET_VERSION, load_split, stratified_sample
from app.evaluation.schemas import BenchmarkConfig
from app.llm.exceptions import ProviderRateLimitError
from app.services.router import KeywordRouter
from app.services.routing.llm import LLMRouter
from tests.conftest import ScriptedLLMProvider


def _config(strategy: str, n: int) -> BenchmarkConfig:
    return BenchmarkConfig(
        strategy=strategy,
        provider=None,
        model=None,
        dataset_version=DATASET_VERSION,
        split="dev",
        sample_size=n,
        seed=42,
        live=False,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@pytest.mark.anyio
async def test_keyword_benchmark_runs() -> None:
    records = load_split("dev")[:12]
    report = await run_benchmark(KeywordRouter(), records, _config("keyword", 12))

    assert report.metrics.total == 12
    assert len(report.results) == 12
    assert 0.0 <= report.metrics.accuracy <= 1.0
    # Keyword routing never errors or uses fallback.
    assert report.metrics.error_rate == 0.0
    assert report.metrics.keyword_fallback_rate == 0.0


@pytest.mark.anyio
async def test_llm_benchmark_with_stub_provider_all_sql() -> None:
    # A stub that always classifies "sql": accuracy equals the fraction of
    # sql-labeled queries in the sample.
    router = LLMRouter(provider=ScriptedLLMProvider(text="sql"))
    records = load_split("dev")[:30]
    report = await run_benchmark(router, records, _config("llm", 30))

    expected_sql = sum(1 for r in records if r.expected == "sql")
    assert report.metrics.correct == expected_sql
    assert all(r.predicted == "sql" for r in report.results)


@pytest.mark.anyio
async def test_benchmark_records_classification_errors() -> None:
    # Mock provider returns non-label text -> every query is an invalid
    # classification -> counted as an error and as incorrect.
    router = LLMRouter(provider=ScriptedLLMProvider(text="not-a-valid-label"))
    records = load_split("dev")[:8]
    report = await run_benchmark(router, records, _config("llm", 8))

    assert report.metrics.error_rate == 1.0
    assert report.metrics.accuracy == 0.0
    assert all(r.error and r.predicted is None for r in report.results)
    assert all(r.error_category == "invalid_classification" for r in report.results)
    assert report.metrics.error_rate_by_category == {"invalid_classification": 8}


@pytest.mark.anyio
async def test_benchmark_records_rate_limit_category() -> None:
    router = LLMRouter(
        provider=ScriptedLLMProvider(
            error=ProviderRateLimitError("the 'gemini' provider is rate limited")
        )
    )
    records = stratified_sample(load_split("dev"), 6, seed=42)
    report = await run_benchmark(router, records, _config("llm", 6))

    assert report.metrics.error_rate == 1.0
    assert all(r.error_category == "rate_limit" for r in report.results)
    assert report.metrics.error_rate_by_category == {"rate_limit": 6}
    # Failures have no token usage, so totals are incomplete / absent.
    assert report.metrics.token_totals_complete is False


@pytest.mark.anyio
async def test_request_pacing_sleeps_between_queries(monkeypatch) -> None:
    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("app.evaluation.benchmark.asyncio.sleep", _fake_sleep)
    records = load_split("dev")[:4]
    await run_benchmark(
        KeywordRouter(), records, _config("keyword", 4), request_delay=0.25
    )
    # One wait between requests; never before the first, and no retries.
    assert sleeps == [0.25, 0.25, 0.25]
