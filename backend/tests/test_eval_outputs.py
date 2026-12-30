"""Tests for benchmark output generation and the CLI (offline)."""

import json
from pathlib import Path

from app.evaluation.cli import main
from app.evaluation.outputs import write_metrics_json, write_results_csv
from app.evaluation.plots import generate_plots
from app.evaluation.schemas import (
    BenchmarkConfig,
    BenchmarkMetrics,
    BenchmarkReport,
    ClassMetrics,
    QueryResult,
)


def _tiny_report() -> BenchmarkReport:
    config = BenchmarkConfig(
        strategy="keyword",
        provider=None,
        model=None,
        dataset_version="synthetic-routing-v1",
        split="dev",
        sample_size=1,
        seed=42,
        live=False,
        timestamp="2026-01-01T00:00:00+00:00",
    )
    result = QueryResult(
        query_id="rag-00-straightforward",
        expected="rag",
        predicted="rag",
        correct=True,
        error=False,
        difficulty="easy",
        category="straightforward",
        strategy="keyword",
        latency_ms=0.5,
    )
    metrics = BenchmarkMetrics(
        total=1,
        correct=1,
        accuracy=1.0,
        error_rate=0.0,
        macro_f1=1.0,
        per_class={"rag": ClassMetrics(precision=1, recall=1, f1=1, support=1)},
        confusion_matrix={"rag": {"rag": 1, "sql": 0, "search": 0, "none": 0}},
        latency_ms_mean=0.5,
        latency_ms_median=0.5,
        latency_ms_p95=0.5,
        total_input_tokens=None,
        total_output_tokens=None,
        total_tokens=None,
        total_cost_usd=None,
        keyword_fallback_rate=0.0,
        cross_provider_fallback_rate=None,
    )
    return BenchmarkReport(config=config, metrics=metrics, results=[result])


def test_write_csv_and_json(tmp_path: Path) -> None:
    report = _tiny_report()
    csv_path = write_results_csv(report, tmp_path / "results.csv")
    json_path = write_metrics_json(report, tmp_path / "metrics.json")

    csv_text = csv_path.read_text(encoding="utf-8").splitlines()
    assert csv_text[0].startswith("query_id,")
    assert len(csv_text) == 2  # header + one row

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["config"]["strategy"] == "keyword"
    assert payload["metrics"]["accuracy"] == 1.0


def test_generate_plots_is_offline_safe(tmp_path: Path) -> None:
    # Must not raise whether or not matplotlib is installed.
    created = generate_plots([_tiny_report()], tmp_path)
    assert isinstance(created, list)


def test_cli_keyword_offline(tmp_path: Path) -> None:
    report = main(
        [
            "--strategy",
            "keyword",
            "--split",
            "dev",
            "--sample-size",
            "12",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert report.config.live is False
    assert report.metrics.total == 12
    assert (tmp_path / "keyword_dev" / "results.csv").exists()
    assert (tmp_path / "keyword_dev" / "metrics.json").exists()
