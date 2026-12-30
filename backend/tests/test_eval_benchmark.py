"""Tests for benchmark execution (offline)."""

from datetime import datetime, timezone

import pytest

from app.evaluation.benchmark import run_benchmark
from app.evaluation.dataset import DATASET_VERSION, load_split
from app.evaluation.schemas import BenchmarkConfig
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
